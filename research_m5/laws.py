"""Stage 112: exact parts found in raw text, with no answers and no grammar.

The text is a list of documents, each a string of bytes.  Nothing is told
about what the bytes mean.  Two things are looked for.

1. Pairs.  A pair (a, b) of different bytes is a counter if in nearly every
   document that has either of them the number of a's read so far minus the
   number of b's never goes below zero and ends at zero.  The share of such
   documents is the support of the pair; a pair is kept when its support is
   at least SUPPORT and it is seen in at least SEEN of the documents.  Each
   byte belongs to at most one pair, the best supported one.  A pair whose
   closer stands right after its opener in more than half of the cases is a
   letter written in two bytes, not a bracket: it is left to the memory.

2. A stack.  The kept pairs are run together as one stack: an opener is
   pushed, a closer should find its own opener on top.  A pair whose closers
   find another opener on top too often (more than MISFIT of them) is taken
   out, the worst first, until every remaining pair fits.

Real text breaks such laws now and then (a bracket inside a quoted string).
The stack therefore does not stop at a misfit: a closer that does not find
its opener on top pops down to the nearest opener of its own kind, or is
skipped if there is none; the number of misfits so far is part of the state.
What the stack gives to the rest of the model is the state before each byte:
the kind of the opener on top (0 when the stack is empty), the depth, the
distance to that opener and the number of misfits so far.
"""
import numpy as np

SUPPORT = 0.9
SEEN = 0.05
MISFIT = 0.05
ADJACENT = 0.5


def find_pairs(docs, support=SUPPORT, seen=SEEN):
    """[(a, b, support, share of documents)] for the counters found in docs."""
    counts = np.stack([np.bincount(np.frombuffer(d, dtype=np.uint8), minlength=256) for d in docs])
    has = counts > 0
    enough = np.flatnonzero(has.mean(0) >= seen)
    found = []
    for a in enough:
        for b in enough:
            if a == b:
                continue
            either = has[:, a] | has[:, b]
            if either.mean() < seen:
                continue
            equal = (counts[:, a] == counts[:, b]) & either
            if equal.sum() < support * either.sum():
                continue
            held, openers, adjacent = 0, 0, 0
            for i in np.flatnonzero(equal):
                x = np.frombuffer(docs[i], dtype=np.uint8)
                walk = np.cumsum((x == a).astype(np.int32) - (x == b).astype(np.int32))
                held += int(walk.min() >= 0)
                openers += int((x == a).sum())
                adjacent += int(((x[:-1] == a) & (x[1:] == b)).sum())
            share = held / either.sum()
            if share >= support and adjacent <= ADJACENT * openers:
                found.append((int(a), int(b), float(share), float(either.mean())))
    found.sort(key=lambda p: -p[2])
    taken, pairs = set(), []
    for a, b, share, part in found:
        if a in taken or b in taken:
            continue
        taken.update((a, b))
        pairs.append((a, b, share, part))
    return pairs


def run_stack(x, starts, pairs):
    """The state of the stack before each byte of the stream x.

    starts marks the first byte of each document (the stack is emptied
    there).  Returns kind (0 = empty, i + 1 = pair i on top), depth, the
    distance in bytes to the opener on top (0 when empty), the number of
    misfits so far in the document, and for each pair the numbers of its
    closers and of its misfitting closers.
    """
    n = len(x)
    kind = np.zeros(n, dtype=np.int16)
    depth = np.zeros(n, dtype=np.int32)
    since = np.zeros(n, dtype=np.int64)
    misfits = np.zeros(n, dtype=np.int32)
    closers = np.zeros(len(pairs), dtype=np.int64)
    wrong = np.zeros(len(pairs), dtype=np.int64)
    if not pairs:
        return kind, depth, since, misfits, closers, wrong
    role = np.zeros(256, dtype=np.int32)
    for i, (a, b) in enumerate((p[0], p[1]) for p in pairs):
        role[a], role[b] = i + 1, -(i + 1)
    events = np.flatnonzero((role[x] != 0) | starts)
    # the state between two events is constant: write it at the events and spread it
    ev_kind = np.zeros(len(events), dtype=np.int16)
    ev_depth = np.zeros(len(events), dtype=np.int32)
    ev_open = np.zeros(len(events), dtype=np.int64)
    ev_miss = np.zeros(len(events), dtype=np.int32)
    stack, miss = [], 0
    xs, st = x[events], starts[events]
    for j in range(len(events)):
        t = int(events[j])
        if st[j]:
            stack, miss = [], 0
        r = int(role[xs[j]])
        if r > 0:
            stack.append((r, t))
        elif r < 0:
            closers[-r - 1] += 1
            if stack and stack[-1][0] == -r:
                stack.pop()
            else:
                wrong[-r - 1] += 1
                miss += 1
                for i in range(len(stack) - 1, -1, -1):
                    if stack[i][0] == -r:
                        del stack[i:]
                        break
        top = stack[-1] if stack else (0, -1)
        ev_kind[j], ev_depth[j], ev_open[j], ev_miss[j] = top[0], len(stack), top[1], miss
    # the state before byte t is the state after the last event before t
    last = np.searchsorted(events, np.arange(n), side="left") - 1
    ok = last >= 0
    kind[ok] = ev_kind[last[ok]]
    depth[ok] = ev_depth[last[ok]]
    misfits[ok] = ev_miss[last[ok]]
    opened = np.where(ok, ev_open[np.maximum(last, 0)], -1)
    since = np.where((kind > 0) & (opened >= 0), np.arange(n) - opened, 0)
    # a document start empties the stack before its first byte
    kind[starts], depth[starts], since[starts], misfits[starts] = 0, 0, 0, 0
    return kind, depth, since, misfits, closers, wrong


def find_stack(docs, support=SUPPORT, seen=SEEN, misfit=MISFIT, log=None):
    """The pairs that work together as one stack: [(a, b, support, misfit rate)]."""
    pairs = find_pairs(docs, support, seen)
    x = np.frombuffer(b"".join(docs), dtype=np.uint8)
    starts = np.zeros(len(x), dtype=bool)
    starts[np.cumsum([0] + [len(d) for d in docs[:-1]])] = True
    while pairs:
        *_, closers, wrong = run_stack(x, starts, pairs)
        rate = wrong / np.maximum(closers, 1)
        if log:
            log("pairs " + ", ".join("%r %r support %.3f misfit %.4f" % (
                bytes([p[0]]), bytes([p[1]]), p[2], r) for p, r in zip(pairs, rate)))
        worst = int(np.argmax(rate))
        if rate[worst] <= misfit:
            return [(p[0], p[1], p[2], float(r)) for p, r in zip(pairs, rate)]
        pairs.pop(worst)
    return []
