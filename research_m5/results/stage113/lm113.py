"""Stage 113: lm.py of stage 112 with a big memory of the corpus (enwik8).

What is new against lm.py: the split "more" (82 MB of enwik8) is counted into
the memory of the corpus not only at test time but also while the network is
taught (a training document looks into the other half of the training text
plus "more"), so that the gate learns how far to trust a memory of 86-90 MB;
the contexts of a big split are computed in pieces cut at document starts
(the same numbers, less memory); --memory train keeps the memory of stage 112
(the training text only); --load reads weights taught on the same corpus.
Everything else is lm.py unchanged.

Stage 112: real text.  A language model of bytes made of a small network,
an exact memory and a stack found in the text itself.

The principle is the one of the earlier stages: what can be held exactly is
held exactly, and the network only reads.  On real text the exact parts are

  * the memory of the corpus ("the encyclopedia"): for the last k bytes,
    k in GLOBAL, how many times each byte followed them in the training
    text.  It is built by counting, in one pass, with no gradient, and it can
    be replaced by the memory of another corpus without touching the weights;
  * the memory of the document: the same counts over the part of the present
    document that has already been read, k in LOCAL;
  * both memories also count what followed the word being written (ASCII
    case folded) with the one or two whole words before it (WORDS);
  * the stack of the bracket pairs that laws.py finds in the raw text.

Each memory with a non-empty count is an expert that says "the next byte is
b with the share of b among the bytes that followed this context".  The
network (an LSTM over the bytes, which also sees the state of the stack) is
one more expert, and a small gate on top of the network mixes the experts:

    p(b) = g_0 p_net(b) + sum_i g_i count_i(context, b) / count_i(context)

The stack then has the last word on what it knows exactly.  A closing byte
that is not the partner of the opener on top of the stack is a misfit; the
mixture's probability of every misfit is multiplied by a small learned price
(one number for each of "no misfit so far in this document", "one", "more")
and the rest is renormalised.  So the exceptions of real text are paid for
in bits, not forbidden.

The gate sees the state of the network and, for each memory, how often the
context was met and how many different bytes followed it; it does not see
the byte to be predicted.  While the network and the gate are trained, the
memory of the corpus that a document sees is built from the other half of
the sources (a source is a file or a book), so that the gate learns how far
to trust a memory that has not read the present text.  At test time the
memory is built from the whole training text.

The rivals are an LSTM and a transformer that read the same bytes and have
no exact parts.  The measure is bits per byte on documents from sources that
were not in the training text.

    python lm.py --corpus results/stage112/data/py-dev --model dm --hidden 256
    python lm.py --corpus ... --model lstm --hidden 256
    python lm.py --corpus ... --model transformer --hidden 128 --layers 2

Options of the cell: --budget N keeps only the N commonest counts of the
memory of the corpus; --load FILE --more reads with weights taught before and
a memory that also holds the split "more"; --search more puts what a search
engine finds in "more" into the memory of each valid and test document.
"""
import argparse
import collections
import copy
import itertools
import math
import os
import re
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import laws  # noqa: E402

BYTE_GLOBAL = (1, 2, 3, 4, 5, 6, 8, 10, 12, 16)
BYTE_LOCAL = (1, 2, 3, 4, 5, 6, 8, 12, 16, 24)
WORDS = ("w1", "w2")     # the word so far with the one or two words before it
GLOBAL = BYTE_GLOBAL + WORDS
LOCAL = BYTE_LOCAL + WORDS
LEAST = 1                # the memory of the corpus keeps the counts met at least this often
SPARE = 0.0              # and this share of the counts met LEAST - 1 times (to fill a budget)
BOS = 256
MULT = np.uint64(0x9E3779B97F4A7C15)
KEEP = np.uint64(0xFFFFFFFFFFFFFF00)
DISTANCES = (16, 64, 256, 1024)


def log(*parts):
    print(*parts, flush=True)


# ---------------------------------------------------------------- the text

class Split:
    """One split of a corpus: the bytes, the documents and their sources."""

    def __init__(self, folder, name):
        self.x = np.fromfile(os.path.join(folder, name + ".bin"), dtype=np.uint8)
        ends = np.fromfile(os.path.join(folder, name + ".idx"), dtype=np.int64)
        source = np.fromfile(os.path.join(folder, name + ".src"), dtype=np.int32)
        begins = np.concatenate([[0], ends[:-1]])
        self.n = len(self.x)
        self.starts = np.zeros(self.n, dtype=bool)
        self.starts[begins] = True
        self.doc = np.repeat(np.arange(len(ends), dtype=np.int32), ends - begins)
        self.half = (source % 2).astype(np.int8)[self.doc]
        self.prev = np.concatenate([[BOS], self.x[:-1].astype(np.int64)])
        self.prev[self.starts] = BOS
        self.docs = [self.x[b:e].tobytes() for b, e in zip(begins, ends)]


def finish(h):
    """Mix the bits of a hash (splitmix64)."""
    h = (h ^ (h >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    h = (h ^ (h >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return h ^ (h >> np.uint64(31))


def contexts(split, orders):
    """Yield (k, hash of the k bytes before each position) for k in orders.

    A context does not reach over the start of a document: the bytes before
    it count as BOS.
    """
    sym = split.x.astype(np.uint64) + np.uint64(1)
    h = np.zeros(split.n, dtype=np.uint64)
    for k in range(1, max(orders) + 1):
        v = np.full(split.n, BOS + 1, dtype=np.uint64)
        v[k:] = np.where(split.doc[k:] == split.doc[:-k], sym[:-k], np.uint64(BOS + 1))
        h = h * MULT + v
        if k in orders:
            yield k, finish(h + np.uint64(k))


LETTER = np.zeros(256, dtype=bool)
LETTER[[c for c in range(256) if chr(c).isalnum() and c < 128 or c == 95 or c >= 128]] = True
FOLD = np.array([c + 32 if 65 <= c <= 90 else c for c in range(256)], dtype=np.int64)
TABLE = np.random.default_rng(112).integers(0, 2 ** 63, size=(256, 64), dtype=np.int64).astype(np.uint64) * np.uint64(2) + np.uint64(1)
SENTINEL = np.uint64(0x5DEECE66D1234567)


def word_contexts(split):
    """Yield ("w1", hash) and ("w2", hash) for every position: the letters of
    the word being written so far (ASCII case folded) with the one or the two
    whole words before it, and the byte just written if it is not a letter.
    A word is a run of letters, digits, "_" and bytes of UTF-8 characters;
    words do not reach over the start of a document."""
    x, n, doc = split.x, split.n, split.doc
    letter = LETTER[x]
    same = np.zeros(n, dtype=bool)
    same[1:] = doc[1:] == doc[:-1]
    begin = letter & ~np.concatenate([[False], letter[:-1] & same[1:]])
    end = letter & ~np.concatenate([letter[1:] & same[1:], [False]])
    starts, ends = np.flatnonzero(begin), np.flatnonzero(end) + 1
    started = np.cumsum(begin)                       # words begun at or before each position
    place = np.where(letter, np.arange(n) - starts[np.maximum(started - 1, 0)], 0)
    e = np.where(letter, TABLE[FOLD[x], np.minimum(place, 63)], np.uint64(0))
    c = np.concatenate([[np.uint64(0)], np.cumsum(e, dtype=np.uint64)])
    word = c[ends] - c[starts]
    wdoc = doc[starts]
    last = np.concatenate([[False], same[1:]])        # the byte before is in the same document
    before = np.concatenate([[0], started[:-1]])      # words begun before each position
    inside = last & np.concatenate([[False], letter[:-1]])
    cur = np.where(inside, before - 1, -1)
    prefix = np.where(inside, c[np.arange(n)] - c[starts[np.maximum(cur, 0)]], np.uint64(0))
    first = np.where(inside, before - 2, before - 1)

    def whole(i):
        ok = (i >= 0) & (wdoc[np.maximum(i, 0)] == doc)
        return np.where(ok, word[np.maximum(i, 0)], SENTINEL)

    prev = np.concatenate([[np.uint64(BOS + 1)], x[:-1].astype(np.uint64) + np.uint64(1)])
    sep = np.where(last & ~inside, prev, np.where(last, np.uint64(0), np.uint64(BOS + 1)))
    w1, w2 = whole(first), whole(first - 1)
    h = prefix * MULT + w1 * np.uint64(0xD6E8FEB86659FD93) + sep * np.uint64(0xA0761D6478BD642F)
    yield "w1", finish(h + np.uint64(101))
    yield "w2", finish(h + w2 * np.uint64(0xE7037ED1A0B428DB) + np.uint64(102))


PIECE = 8_000_000


class Piece:
    def __init__(self, split, a, b):
        self.x, self.doc, self.n = split.x[a:b], split.doc[a:b], b - a


def pieces(split):
    """Cut a split at document starts into pieces of about PIECE bytes."""
    starts = np.flatnonzero(split.starts)
    cuts, at = [0], 0
    while at + PIECE < split.n:
        i = np.searchsorted(starts, at + PIECE)
        if i >= len(starts) or starts[i] <= at:
            break
        at = int(starts[i])
        cuts.append(at)
    cuts.append(split.n)
    return [Piece(split, a, b) for a, b in zip(cuts[:-1], cuts[1:]) if b > a]


def context_of(split, k):
    """The hash of context k (a byte order or "w1", "w2") at every position.
    Contexts do not reach over the start of a document, so the pieces give
    exactly the numbers of the whole split."""
    out = []
    for piece in (pieces(split) if split.n > PIECE else [split]):
        gen = word_contexts(piece) if k in WORDS else contexts(piece, {k})
        out.append(dict(gen)[k])
    return np.concatenate(out) if len(out) > 1 else out[0]


def kept(pair, count):
    """Which counts the memory keeps: those met at least LEAST times and a
    fixed share SPARE of those met LEAST - 1 times, picked by their key."""
    keep = count >= LEAST
    if SPARE > 0:
        lucky = ((pair * MULT) >> np.uint64(40)).astype(np.float64) / 2.0 ** 24 < SPARE
        keep |= (count == LEAST - 1) & lucky
    return keep


def fit_budget(budget, splits):
    """Set LEAST and SPARE so that the memory of the corpus built from the
    splits holds about `budget` counts in all orders together: the commonest
    are kept."""
    global LEAST, SPARE
    orders = {k for k in GLOBAL if isinstance(k, int)}
    words = any(k in WORDS for k in GLOBAL)
    hist = np.zeros(66, dtype=np.int64)
    streams = [itertools.chain(contexts(s, orders), word_contexts(s) if words else ()) for s in splits]
    x = np.concatenate([s.x for s in splits]).astype(np.uint64)
    for parts in zip(*streams):
        if parts[0][0] in GLOBAL:
            z = np.concatenate([p[1] for p in parts])
            _, count = np.unique((z & KEEP) | x, return_counts=True)
            hist += np.bincount(np.minimum(count, 65), minlength=66)
    at_least = np.cumsum(hist[::-1])[::-1]             # at_least[c]: counts met c times or more
    if at_least[1] <= budget:
        LEAST, SPARE = 1, 0.0
    else:
        LEAST = int(np.flatnonzero(at_least <= budget)[0])
        SPARE = float(budget - at_least[LEAST]) / max(hist[LEAST - 1], 1)
    log("the budget of the memory of the corpus: %d counts of %d; kept those met at least %d times and %.3f of those "
        "met %d times" % (budget, at_least[1], LEAST, SPARE, LEAST - 1))


class Table:
    """The counts of one order of the memory of a corpus."""

    def __init__(self, z, x):
        self.pair, self.count = np.unique((z & KEEP) | x.astype(np.uint64), return_counts=True)
        if LEAST > 1:
            keep = kept(self.pair, self.count)
            self.pair, self.count = self.pair[keep], self.count[keep]
        self.context, first, self.distinct = np.unique(self.pair >> np.uint64(8), return_index=True,
                                                       return_counts=True)
        self.total = np.add.reduceat(self.count, first)
        self.most = np.maximum.reduceat(self.count, first)

    def look(self, z):
        """For each context: times met, different followers, the count of the commonest."""
        q = z >> np.uint64(8)
        i = np.minimum(np.searchsorted(self.context, q), len(self.context) - 1)
        hit = self.context[i] == q
        return (np.where(hit, self.total[i], 0), np.where(hit, self.distinct[i], 0),
                np.where(hit, self.most[i], 0))

    def follow(self, z, b):
        """How many times byte b followed each context."""
        q = (z & KEEP) | b.astype(np.uint64)
        i = np.minimum(np.searchsorted(self.pair, q), len(self.pair) - 1)
        return np.where(self.pair[i] == q, self.count[i], 0)


def earlier(key):
    """For each position, the number of earlier positions with the same key,
    with the sorting order and the start of each run of equal keys in it."""
    order = np.argsort(key, kind="stable")
    ks = key[order]
    new = np.ones(len(key), dtype=bool)
    new[1:] = ks[1:] != ks[:-1]
    place = np.arange(len(key))
    begin = np.maximum.accumulate(np.where(new, place, 0))
    rank = np.empty(len(key), dtype=np.int64)
    rank[order] = place - begin
    return rank, order, begin


def share(count, total):
    return (count / np.maximum(total, 1)).astype(np.float16)


class Features:
    """What the exact parts say at every position of a split."""

    def __init__(self, n, closers):
        g, l = len(GLOBAL), len(LOCAL)
        self.gp = np.zeros((n, g), dtype=np.float16)      # share of the true byte
        self.gn = np.zeros((n, g), dtype=np.float16)      # log of times met
        self.gd = np.zeros((n, g), dtype=np.float16)      # log of different followers
        self.gm = np.zeros((n, g), dtype=np.float16)      # share of the commonest follower
        self.lp = np.zeros((n, l), dtype=np.float16)
        self.ln = np.zeros((n, l), dtype=np.float16)
        self.ld = np.zeros((n, l), dtype=np.float16)
        self.kind = np.zeros(n, dtype=np.int64)
        self.depth = np.zeros(n, dtype=np.int64)
        self.since = np.zeros(n, dtype=np.int64)
        self.misfits = np.zeros(n, dtype=np.int64)
        # the share each memory gives to each closing byte
        self.closers = closers
        self.gc = np.zeros((n, g, len(closers)), dtype=np.float16)
        self.lc = np.zeros((n, l, len(closers)), dtype=np.float16)

    def set_global(self, j, table, z, x, rows=None):
        rows = slice(None) if rows is None else rows
        total, distinct, most = table.look(z)
        self.gp[rows, j] = share(table.follow(z, x), total)
        self.gn[rows, j] = np.log1p(total) / 8.0
        self.gd[rows, j] = np.log1p(distinct) / 4.0
        self.gm[rows, j] = share(most, total)
        for c, byte in enumerate(self.closers):
            self.gc[rows, j, c] = share(table.follow(z, np.full(len(z), byte, dtype=np.uint8)), total)

    def set_local(self, j, z, split):
        z = z + split.doc.astype(np.uint64) * MULT
        total, order, begin = earlier(z >> np.uint64(8))
        same, _, _ = earlier((z & KEEP) | split.x.astype(np.uint64))
        first = (same == 0)[order]
        before = np.cumsum(first) - first
        distinct = np.empty(split.n, dtype=np.int64)
        distinct[order] = before - before[begin]
        self.lp[:, j] = share(same, total)
        self.ln[:, j] = np.log1p(total) / 8.0
        self.ld[:, j] = np.log1p(distinct) / 4.0
        for c, b in enumerate(self.closers):
            is_b = (split.x == b)[order]
            before = np.cumsum(is_b) - is_b
            count = np.empty(split.n, dtype=np.int64)
            count[order] = before - before[begin]
            self.lc[:, j, c] = share(count, total)


def exact_parts(train, valid, test, pairs, more=None):
    """The features of the three splits.  The training text looks into the
    memory built from the other half of its sources and, with `more`, also
    from that extra text; the valid and the test text look into the memory
    built from the whole training text and `more`."""
    closers = [p[1] for p in pairs]
    feats = {}
    for name, split in (("train", train), ("valid", valid), ("test", test)):
        starts = split.starts
        kind, depth, since, misfits, _, _ = laws.run_stack(split.x, starts, pairs)
        f = Features(split.n, closers)
        f.kind, f.depth, f.since, f.misfits = kind.astype(np.int64), depth.astype(np.int64), since, misfits.astype(np.int64)
        feats[name] = f
    a, b = train.half == 0, train.half == 1
    counts = 0
    for k in list(dict.fromkeys(GLOBAL + LOCAL)):
        zt, zv, zs = (context_of(s, k) for s in (train, valid, test))
        if k in GLOBAL:
            j = GLOBAL.index(k)
            zm = context_of(more, k) if more is not None else None
            for mine, other in ((a, b), (b, a)):
                if more is not None:
                    table = Table(np.concatenate([zt[other], zm]), np.concatenate([train.x[other], more.x]))
                else:
                    table = Table(zt[other], train.x[other])
                feats["train"].set_global(j, table, zt[mine], train.x[mine], rows=mine)
                del table
            table = Table(np.concatenate([zt, zm]), np.concatenate([train.x, more.x])) if more is not None \
                else Table(zt, train.x)
            counts += len(table.pair)
            for name, split, z in (("valid", valid, zv), ("test", test, zs)):
                feats[name].set_global(j, table, z, split.x)
            del table, zm
        if k in LOCAL:
            j = LOCAL.index(k)
            for name, split, z in (("train", train, zt), ("valid", valid, zv), ("test", test, zs)):
                feats[name].set_local(j, z, split)
        log("  context %s done" % (k,))
    log("the memory of the corpus holds %d counts from %d bytes of text" % (
        counts, train.n + (more.n if more is not None else 0)))
    return feats


# ---------------------------------------------------------------- the search

SEARCH_QUERY = 2048       # bytes of a document read before the search is made
SEARCH_BYTES = 65536      # bytes of found text put into the memory of the document
WORD = re.compile(rb"[a-z0-9_\x80-\xff]+")


def words_of(blob):
    return WORD.findall(blob.lower())


class Search:
    """An ordinary search engine (BM25 over words) on the documents of a pool."""

    def __init__(self, docs, k1=1.2, b=0.75):
        self.docs, self.k1, self.b = docs, k1, b
        self.tf = [collections.Counter(words_of(d)) for d in docs]
        self.length = np.array([sum(t.values()) for t in self.tf], dtype=float)
        self.mean = max(self.length.mean(), 1.0) if len(docs) else 1.0
        df = collections.Counter(w for t in self.tf for w in t)
        self.idf = {w: math.log(1 + (len(docs) - c + 0.5) / (c + 0.5)) for w, c in df.items()}

    def find(self, query):
        """The documents with a positive score, best first, and their text up to SEARCH_BYTES."""
        q = set(words_of(query)) & self.idf.keys()
        score = np.zeros(len(self.docs))
        for i, t in enumerate(self.tf):
            norm = self.k1 * (1 - self.b + self.b * self.length[i] / self.mean)
            score[i] = sum(self.idf[w] * t[w] * (self.k1 + 1) / (t[w] + norm) for w in q if w in t)
        found, picked = b"", 0
        for i in np.argsort(-score, kind="stable"):
            if score[i] <= 0 or len(found) >= SEARCH_BYTES:
                break
            found += self.docs[i][:SEARCH_BYTES - len(found)]
            picked += 1
        return found, picked


class Joined:
    """Text found by the search put in front of each document of a split."""

    def __init__(self, x, doc):
        self.x, self.doc, self.n = x, doc, len(x)


def search_memory(f, split, pool):
    """From byte SEARCH_QUERY of each document on, the memory of the document
    also holds the text that the search found with the first SEARCH_QUERY
    bytes of the document as the query (the found text counts as read before
    the document).  The bytes before that point are read as before."""
    engine = Search(pool)
    begins = np.flatnonzero(split.starts)
    xs, docs, mine, theirs, at, total, picked = [], [], [], [], 0, 0, 0
    for d, (b, blob) in enumerate(zip(begins, split.docs)):
        found, p = engine.find(blob[:SEARCH_QUERY])
        total, picked = total + len(found), picked + p
        xs += [np.frombuffer(found, dtype=np.uint8), np.frombuffer(blob, dtype=np.uint8)]
        docs.append(np.full(len(found) + len(blob), d, dtype=np.int32))
        after = np.arange(SEARCH_QUERY, len(blob))
        mine.append(b + after)
        theirs.append(at + len(found) + after)
        at += len(found) + len(blob)
    joined = Joined(np.concatenate(xs), np.concatenate(docs))
    mine, theirs = np.concatenate(mine), np.concatenate(theirs)
    tmp = Features.__new__(Features)
    l, c = len(LOCAL), len(f.closers)
    tmp.closers = f.closers
    tmp.lp, tmp.ln, tmp.ld = (np.zeros((joined.n, l), dtype=np.float16) for _ in range(3))
    tmp.lc = np.zeros((joined.n, l, c), dtype=np.float16)
    orders = {k for k in LOCAL if isinstance(k, int)}
    words = any(k in WORDS for k in LOCAL)
    for k, z in itertools.chain(contexts(joined, orders), word_contexts(joined) if words else ()):
        if k in LOCAL:
            tmp.set_local(LOCAL.index(k), z, joined)
    for a in ("lp", "ln", "ld", "lc"):
        getattr(f, a)[mine] = getattr(tmp, a)[theirs]
    return len(begins), picked, total


# ---------------------------------------------------------------- the models

class Reader(nn.Module):
    """An LSTM over the bytes; with experts > 0 it also mixes the memories."""

    def __init__(self, hidden, closers=(), experts=0, signals=0, emb=64, gate=64, dropout=0.0):
        super().__init__()
        self.dropout = dropout
        kinds = len(closers)
        self.kinds, self.experts, self.decides = kinds, experts, kinds > 0
        self.register_buffer("closers", torch.tensor(list(closers), dtype=torch.long))
        self.emb = nn.Embedding(BOS + 1, emb)
        extra = 0
        if kinds:
            self.kind = nn.Embedding(kinds + 1, 8)
            self.depth = nn.Embedding(8, 4)
            self.misfit = nn.Embedding(3, 2)
            self.price = nn.Parameter(torch.full((3,), -4.0))
            extra = 14
        self.lstm = nn.LSTM(emb + extra, hidden, batch_first=True)
        self.out = nn.Linear(hidden, 256)
        if experts:
            self.gate = nn.Sequential(nn.Linear(hidden + signals + extra, gate), nn.Tanh(),
                                      nn.Linear(gate, experts + 1))

    def forward(self, prev, state=None, stack=None, signals=None, have=None):
        """Log-probabilities of the network, log-weights of the gate, the new state."""
        e = self.emb(prev)
        if self.kinds:
            kind, depth, misfits = stack
            s = torch.cat([self.kind(kind), self.depth(depth.clamp(max=7)), self.misfit(misfits.clamp(max=2))], -1)
            e = torch.cat([e, s], -1)
        h, state = self.lstm(e, state)
        if self.dropout:
            h = F.dropout(h, self.dropout, self.training)
        logp = F.log_softmax(self.out(h), -1)
        if not self.experts:
            return logp, None, state
        g = [h, signals] + ([s] if self.kinds else [])
        g = self.gate(torch.cat(g, -1))
        g = g.masked_fill(~have, float("-inf"))
        return logp, F.log_softmax(g, -1), state


class Block(nn.Module):
    def __init__(self, width, heads, dropout=0.0):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.n1, self.n2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv, self.proj = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.ff = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x):
        b, t, w = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, t, 3, self.heads, w // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        a, f = self.proj(a.transpose(1, 2).reshape(b, t, w)), None
        if self.dropout:
            a = F.dropout(a, self.dropout, self.training)
        x = x + a
        f = self.ff(self.n2(x))
        if self.dropout:
            f = F.dropout(f, self.dropout, self.training)
        return x + f


class Transformer(nn.Module):
    """A transformer that sees the last `context` bytes."""

    def __init__(self, width, layers, context, heads=4, dropout=0.0):
        super().__init__()
        self.context = context
        self.emb = nn.Embedding(BOS + 1, width)
        self.pos = nn.Embedding(context, width)
        self.blocks = nn.ModuleList([Block(width, heads, dropout) for _ in range(layers)])
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, 256)

    def forward(self, prev):
        x = self.emb(prev) + self.pos(torch.arange(prev.shape[1], device=prev.device))
        for block in self.blocks:
            x = block(x)
        return F.log_softmax(self.out(self.norm(x)), -1)


def weights(model):
    return sum(p.numel() for p in model.parameters())


# ---------------------------------------------------------------- reading

class Lesson:
    """The tensors of a split that a model needs."""

    def __init__(self, split, feats=None, switch=None):
        self.n = split.n
        self.x = torch.from_numpy(split.x.astype(np.int64))
        self.prev = torch.from_numpy(split.prev)
        self.f = feats
        self.switch = switch          # which experts are switched on (a 0/1 vector) or None

    def stack(self, idx):
        f = self.f
        return tuple(torch.from_numpy(a[idx]) for a in (f.kind, f.depth, f.misfits))

    def experts(self, idx):
        """Signals for the gate, which experts have something to say, the share
        each gives to the true byte."""
        f = self.f
        gn, gd, gm, gp = (torch.from_numpy(a[idx].astype(np.float32)) for a in (f.gn, f.gd, f.gm, f.gp))
        ln, ld, lp = (torch.from_numpy(a[idx].astype(np.float32)) for a in (f.ln, f.ld, f.lp))
        hg, hl = gn > 0, ln > 0
        if self.switch is not None:
            hg = hg & self.switch[:len(GLOBAL)]
            hl = hl & self.switch[len(GLOBAL):]
        zero = torch.zeros_like
        gn, gd, gm, gp = (torch.where(hg, a, zero(a)) for a in (gn, gd, gm, gp))
        ln, ld, lp = (torch.where(hl, a, zero(a)) for a in (ln, ld, lp))
        signals = torch.cat([hg.float(), gn, gd, gm, hl.float(), ln, ld], -1)
        have = torch.cat([torch.ones_like(hg[..., :1]), hg, hl], -1)
        closing = None
        if f.gc.shape[-1]:
            closing = torch.cat([torch.from_numpy(f.gc[idx].astype(np.float32)),
                                 torch.from_numpy(f.lc[idx].astype(np.float32))], -2)
            closing = closing * have[..., 1:, None]
        return signals, have, torch.cat([gp, lp], -1), closing


SIGNALS = 4 * len(GLOBAL) + 3 * len(LOCAL)
EXPERTS = len(GLOBAL) + len(LOCAL)


def read(model, lesson, idx, state, dm, closers=None):
    """Log-probability of the true byte at the positions idx [streams, steps],
    the probabilities of the closing bytes (if asked for) and the new state."""
    device = model.out.weight.device
    x, prev = lesson.x[idx].to(device), lesson.prev[idx].to(device)
    kinds = getattr(model, "kinds", 0)
    stack = tuple(v.to(device) for v in lesson.stack(idx)) if kinds else None
    if not dm:
        logp, _, state = model(prev, state, stack)
        close = torch.exp(logp[..., closers]) if closers else None
        return logp.gather(-1, x[..., None])[..., 0], close, state
    signals, have, shares, closing = (v if v is None else v.to(device) for v in lesson.experts(idx))
    logp, logg, state = model(prev, state, stack, signals, have)
    g = torch.exp(logg)
    p = g[..., 0] * torch.exp(logp.gather(-1, x[..., None])[..., 0]) + (g[..., 1:] * shares).sum(-1)
    close = None
    if kinds and model.decides:
        # the stack has the last word: a closing byte that does not fit costs its price
        close = g[..., :1] * torch.exp(logp[..., model.closers]) + (g[..., 1:, None] * closing).sum(-2)
        kind, _, misfits = stack
        misfit = kind[..., None] != torch.arange(1, kinds + 1, device=device)
        price = torch.sigmoid(model.price)[misfits.clamp(max=2)]
        rest = 1 - (1 - price) * (close * misfit).sum(-1)
        mine = ((x[..., None] == model.closers) & misfit).any(-1)
        p = p * torch.where(mine, price, torch.ones_like(price)) / rest
        close = close * torch.where(misfit, price[..., None], torch.ones_like(close)) / rest[..., None]
    elif closers and closing is not None:
        close = g[..., :1] * torch.exp(logp[..., closers]) + (g[..., 1:, None] * closing).sum(-2)
    return torch.log(p.clamp_min(1e-30)), close, state


def keep_best(model, best, epoch, bits):
    """After each epoch the weights are kept if the valid text is read better than before."""
    log("epoch %d  valid bits %.4f" % (epoch + 1, bits))
    if best is None or bits < best[0]:
        return bits, epoch + 1, copy.deepcopy(model.state_dict())
    return best


def restore_best(model, best):
    if best is not None:
        model.load_state_dict(best[2])
        log("kept the weights of epoch %d" % best[1])


def save_point(path, model, opt, epoch, done, best, gen=None):
    """After each epoch everything needed to go on is written down, so that a
    run cut short can be continued from the last finished epoch."""
    if path:
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), epoch=epoch, done=done, best=best,
                        gen=gen.get_state() if gen is not None else None, rng=torch.get_rng_state()), path + ".part")
        os.replace(path + ".part", path)


def load_point(path, model, opt, gen=None):
    if not path or not os.path.exists(path):
        return 0, 0, None
    point = torch.load(path, weights_only=False, map_location=model.out.weight.device)
    model.load_state_dict(point["model"])
    opt.load_state_dict(point["opt"])
    torch.set_rng_state(point["rng"])
    if gen is not None:
        gen.set_state(point["gen"])
    log("continued after epoch %d" % point["epoch"])
    return point["epoch"], point["done"], point["best"]


def train_stream(model, lesson, dm, epochs, lr, streams=32, steps=128, clip=1.0, report=200, valid=None, point=""):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    length = lesson.n // streams
    per_epoch = length // steps
    total = epochs * per_epoch
    base = torch.arange(streams)[:, None] * length
    began, run = time.time(), 0.0
    first, done, best = load_point(point, model, opt)
    start = done
    for epoch in range(first, epochs):
        state = None
        for s in range(per_epoch):
            rate = lr * min(1.0, (done + 1) / 100) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * done / total)))
            for group in opt.param_groups:
                group["lr"] = rate
            idx = base + s * steps + torch.arange(steps)[None, :]
            ll, _, state = read(model, lesson, idx, state, dm)
            state = tuple(v.detach() for v in state)
            loss = -ll.mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            done += 1
            run = loss.item() if done == start + 1 else 0.98 * run + 0.02 * loss.item()
            if done % report == 0:
                log("step %5d of %d  bits %.4f  %.0f bytes a second" % (
                    done, total, run / math.log(2), (done - start) * streams * steps / (time.time() - began)))
        if valid is not None:
            best = keep_best(model, best, epoch, evaluate_stream(model, valid, dm)["bits"])
        save_point(point, model, opt, epoch + 1, done, best)
    restore_best(model, best)


@torch.no_grad()
def evaluate_stream(model, lesson, dm, streams=16, steps=256, warm=2048, closers=None):
    """Bits per byte; each of the parallel streams first reads `warm` bytes
    before its own part, so that no stream starts cold."""
    model.eval()
    part = -(-lesson.n // streams)
    idx_all = torch.arange(streams)[:, None] * part - warm + torch.arange(part + warm)[None, :]
    ok_all = (idx_all >= 0) & (idx_all < lesson.n) & (torch.arange(part + warm)[None, :] >= warm)
    idx_all = idx_all.clamp(0, lesson.n - 1)
    ll_all = torch.zeros(lesson.n)
    close_all = torch.zeros(lesson.n, len(closers)) if closers else None
    state = None
    for s in range(0, part + warm, steps):
        idx, ok = idx_all[:, s:s + steps], ok_all[:, s:s + steps]
        ll, close, state = read(model, lesson, idx, state, dm, closers)
        ll_all[idx[ok]] = ll.cpu()[ok]
        if closers and close is not None:
            close_all[idx[ok]] = close.cpu()[ok]
    model.train()
    return dict(bits=-ll_all.mean().item() / math.log(2), ll=ll_all, close=close_all)


def train_windows(model, lesson, epochs, lr, tokens=4096, clip=1.0, report=200, valid=None, seed=0, point=""):
    device = model.out.weight.device
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    w = model.context
    batch = max(1, tokens // w)
    per_epoch = (lesson.n // w - 1) // batch
    total = epochs * per_epoch
    gen = torch.Generator().manual_seed(seed)
    began, run = time.time(), 0.0
    first, done, best = load_point(point, model, opt, gen)
    start = done
    for epoch in range(first, epochs):
        shift = int(torch.randint(0, w, (1,), generator=gen))
        order = torch.randperm(lesson.n // w - 1, generator=gen)
        for s in range(per_epoch):
            rate = lr * min(1.0, (done + 1) / 100) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * done / total)))
            for group in opt.param_groups:
                group["lr"] = rate
            idx = shift + order[s * batch:(s + 1) * batch, None] * w + torch.arange(w)[None, :]
            logp = model(lesson.prev[idx].to(device))
            loss = -logp.gather(-1, lesson.x[idx].to(device)[..., None]).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            done += 1
            run = loss.item() if done == start + 1 else 0.98 * run + 0.02 * loss.item()
            if done % report == 0:
                log("step %5d of %d  bits %.4f  %.0f bytes a second" % (
                    done, total, run / math.log(2), (done - start) * batch * w / (time.time() - began)))
        if valid is not None:
            best = keep_best(model, best, epoch, evaluate_windows(model, valid)["bits"])
        save_point(point, model, opt, epoch + 1, done, best, gen)
    restore_best(model, best)


@torch.no_grad()
def evaluate_windows(model, lesson, batch=32, closers=None):
    """Bits per byte; the windows overlap by half, and a byte is scored in the
    window where it has at least half a window of bytes before it."""
    model.eval()
    w = model.context
    half = w // 2
    firsts = torch.arange(0, max(1, lesson.n - half), half)
    ll_all = torch.zeros(lesson.n)
    close = torch.zeros(lesson.n, len(closers)) if closers else None
    for s in range(0, len(firsts), batch):
        idx = firsts[s:s + batch, None] + torch.arange(w)[None, :]
        ok = idx < lesson.n
        ok[:, :half] &= (firsts[s:s + batch, None] == 0)
        idx = idx.clamp(max=lesson.n - 1)
        logp = model(lesson.prev[idx].to(model.out.weight.device)).cpu()
        ll_all[idx[ok]] = logp.gather(-1, lesson.x[idx][..., None])[..., 0][ok]
        if closers:
            close[idx[ok]] = torch.exp(logp[ok][:, closers])
    model.train()
    return dict(bits=-ll_all.mean().item() / math.log(2), ll=ll_all, close=close)


# ---------------------------------------------------------------- the report

def memory_alone(f):
    """Bits per byte of the memory of the corpus with no network and no
    gradient at all: the counts are chained from the short contexts to the
    long ones by the classical rule of Witten and Bell (a context met n times
    with d different followers is trusted n / (n + d))."""
    p = np.full(len(f.gp), 1 / 256)
    for j in (j for j, k in enumerate(GLOBAL) if isinstance(k, int)):
        n, d = np.expm1(8.0 * f.gn[:, j].astype(np.float64)), np.expm1(4.0 * f.gd[:, j].astype(np.float64))
        p = np.where(n > 0.5, (n * f.gp[:, j] + d * p) / np.maximum(n + d, 1e-9), p)
    return -np.log2(p).mean()


def closing(result, stack, split, pairs):
    """Which closing byte the model gives the most probability where one
    stands and the stack is not empty: right answers by the distance to the
    opener on top, and how often the top of the stack itself is right."""
    kind, since = stack
    closers = [p[1] for p in pairs]
    where = np.flatnonzero((kind > 0) & np.isin(split.x, closers))
    if len(where) == 0:
        return []
    truth = np.array([closers.index(b) for b in split.x[where]])
    right = result["close"][torch.from_numpy(where)].argmax(-1).numpy() == truth
    by_stack = kind[where] - 1 == truth
    since = since[where]
    rows, low = [], 0
    for high in DISTANCES + (10 ** 9,):
        pick = (since > low) & (since <= high)
        rows.append((low, high, int(pick.sum()), int(right[pick].sum()), int(by_stack[pick].sum())))
        low = high
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--model", choices=("dm", "lstm", "transformer"), required=True)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--context", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="use only the first bytes of the training text")
    ap.add_argument("--no-stack", action="store_true")
    ap.add_argument("--no-global", action="store_true")
    ap.add_argument("--no-local", action="store_true")
    ap.add_argument("--save", default="")
    ap.add_argument("--load", default="", help="read a trained model and only test it on this corpus")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--point", default="", help="a file to continue from if the run is cut short")
    ap.add_argument("--memory", default="all", choices=("all", "train"),
                    help="all: the memory of the corpus holds the training text and the split 'more' (also while the "
                         "network is taught); train: the training text only, as in stage 112")
    ap.add_argument("--no-words", action="store_true", help="no memories of words, only of bytes")
    ap.add_argument("--search", default="", choices=("", "more", "train"),
                    help="put what a search of this split finds into the memory of each valid and test document")
    ap.add_argument("--least", type=int, default=1,
                    help="the memory of the corpus keeps only the counts met at least this often")
    ap.add_argument("--budget", type=float, default=0,
                    help="the memory of the corpus keeps about this many counts in all, the commonest")
    args = ap.parse_args()
    global GLOBAL, LOCAL, SIGNALS, EXPERTS, LEAST
    if args.no_words:
        GLOBAL, LOCAL = BYTE_GLOBAL, BYTE_LOCAL
    SIGNALS, EXPERTS = 4 * len(GLOBAL) + 3 * len(LOCAL), len(GLOBAL) + len(LOCAL)
    LEAST = args.least
    if LEAST > 1:
        log("the memory of the corpus keeps only the counts met at least %d times" % LEAST)
    torch.manual_seed(args.seed)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    began = time.time()
    name = os.path.basename(os.path.normpath(args.corpus))
    train, valid, test = (Split(args.corpus, s) for s in ("train", "valid", "test"))
    if args.limit:
        train.n = args.limit
        for field in ("x", "starts", "doc", "half", "prev"):
            setattr(train, field, getattr(train, field)[:args.limit])
    pairs = laws.find_stack(train.docs, log=log)
    log("corpus %s  train %d  valid %d  test %d bytes" % (name, train.n, valid.n, test.n))
    log("stack  " + (", ".join("%r %r support %.3f misfit %.4f" % (bytes([a]), bytes([b]), s, m)
                               for a, b, s, m in pairs) or "no pairs found"))
    dm = args.model == "dm"
    closers = [p[1] for p in pairs]
    use_stack = dm and bool(pairs) and not args.no_stack and not args.load
    more = Split(args.corpus, "more") if dm and args.memory == "all" else None
    if more is not None:
        log("the memory of the corpus also holds %d bytes that the network is not taught on" % more.n)
    if dm and args.budget:
        fit_budget(int(args.budget), [train] + ([more] if more else []))
    feats = exact_parts(train, valid, test, pairs, more) if dm else None
    if dm and args.search:
        pool = Split(args.corpus, args.search).docs
        for which, split in (("valid", valid), ("test", test)):
            n, picked, total = search_memory(feats[which], split, pool)
            log("search in %s (%d documents): %d %s documents found %d documents, %d bytes in all" % (
                args.search, len(pool), n, which, picked, total))
    kind, _, since, _, _, _ = laws.run_stack(test.x, test.starts, pairs)
    log("exact parts ready in %.0f s" % (time.time() - began))
    if dm:
        log("MEMORY %s the memory of the corpus alone, no network, no gradient: %.4f bits per byte on the test text"
            % (name, memory_alone(feats["test"])))
    switch = None
    if dm and (args.no_global or args.no_local):
        switch = torch.cat([torch.full((len(GLOBAL),), not args.no_global),
                            torch.full((len(LOCAL),), not args.no_local)])
    lessons = [Lesson(s, feats[n] if feats else None, switch) for n, s in
               (("train", train), ("valid", valid), ("test", test))]
    if args.load:
        model = torch.load(args.load, weights_only=False, map_location=args.device)
    elif args.model == "transformer":
        model = Transformer(args.hidden, args.layers, args.context, dropout=args.dropout)
    else:
        model = Reader(args.hidden, closers=closers if use_stack else (),
                       experts=EXPERTS if dm else 0, signals=SIGNALS, dropout=args.dropout)
    model.to(args.device)
    log("model %s  weights %d" % (args.model, weights(model)))
    if not args.load:
        if args.model == "transformer":
            train_windows(model, lessons[0], args.epochs, args.lr, valid=lessons[1], seed=args.seed, point=args.point)
        else:
            train_stream(model, lessons[0], dm, args.epochs, args.lr, valid=lessons[1], point=args.point)
    if args.save:
        torch.save(model.cpu(), args.save)
        model.to(args.device)
    out = {}
    for which, lesson in (("valid", lessons[1]), ("test", lessons[2])):
        if args.model == "transformer":
            out[which] = evaluate_windows(model, lesson, closers=closers)
        else:
            out[which] = evaluate_stream(model, lesson, dm, closers=closers)
    label = args.model + ("-" + str(args.hidden)) + ("x%d" % args.layers if args.model == "transformer" else "")
    if dm:
        label += "".join(t for t, off in (("-nostack", args.no_stack), ("-noglobal", args.no_global),
                                          ("-nolocal", args.no_local), ("-nowords", args.no_words)) if off)
        label += "-mem%gm" % (args.budget / 1e6) if args.budget else "-least%d" % LEAST if LEAST > 1 else ""
        label += "-memtrain" if args.memory == "train" else ""
    if args.dropout:
        label += "-drop%g" % args.dropout
    if args.load:
        label = "from-" + os.path.basename(args.load) + ("-memtrain" if args.memory == "train" else "") + (
            "-least%d" % LEAST if LEAST > 1 else "")
    if args.search:
        label += "-search-" + args.search
    rows = closing(out["test"], (kind, since), test, pairs) if pairs and not args.load else []
    for low, high, count, right, by_stack in rows:
        log("CLOSING %s %s distance %d..%s  count %d  right %d  stack %d" % (
            name, label, low + 1, high if high < 10 ** 9 else "inf", count, right, by_stack))
    log("RESULT %s %s weights %d valid %.4f test %.4f minutes %.1f" % (
        name, label, weights(model), out["valid"]["bits"], out["test"]["bits"], (time.time() - began) / 60))
    if args.point and os.path.exists(args.point):
        os.remove(args.point)


if __name__ == "__main__":
    main()
