"""The exact search of the cell (stage 110): a machine of exact parts found without a gradient.

On the tasks of stage 109 the gradient was the weak place: the machine was in the bank of parts, and the network did not
find it (Shuffle-2 with two counters: 96 % of what was taught) or found it smeared over thousands of rows. But where
the symbols are already symbols there is nothing for a network to read, and the Dream Machine itself finds its rules
by a search, not by a network. So here the machine is searched for directly, by three old tools:

  - The control, by merging states (RPNI, Oncina and Garcia 1992). The stories taught are a tree with the answer in
    every node; nodes are merged from the root while no two answers clash; what is left is the control: a finite
    table (state, what is read) -> state, and the answer of every state.
  - The parts, by a plan gone through one by one. A part (a counter; two counters and which holds more; a tape taken
    from the end it was written at, a stack, or from the other end, a queue) is moved by the symbol alone: the plan
    says what every symbol does to it. Every plan of a kind is tried; under a plan the control reads, at every symbol,
    the symbol and the readings of the part before and after the step (a counter: 0, 1, 2, '3 or more'; a tape: its
    symbol at the taking end, or nothing).
  - Counters by linear algebra, when the plans are too many or an action depends on a mode. If some answer means
    'every counter is at zero', the actions of a counter are a vector of -1, 0, +1 at right angles to the counts of the
    symbols of every story with that answer, and it never goes below zero on the way there. With a mode (one of two,
    switched by the symbols: inside quotes or outside) every way of switching is gone through. Such counters are read
    in two ways, and the price chooses: which of them are at zero; or, shortly, 'something was taken from an empty
    one' and 'all are at zero' (with six counters the first reading has thousands of values, most never met).

  Two checks, both on the taught stories alone. A plan is kept only if the control found from the shorter stories (up
  to two thirds of the longest) is never wrong on an answer of the longer ones it is sure of, and is sure of half of
  them: merging is too willing (of brackets it makes an automaton of the depths it saw often), and the longer stories
  go deeper. Of the plans kept, the machine of the lowest price in bits wins: transitions * log2(states), and the bits
  of the plan.

  'Sure': every transition used on the way to the answer was used on the stories taught. A step never taught leaves
  the control where it is, and the answer is said to be a guess.

No weights anywhere. When no machine is found, dmcell.py teaches the cell of stage 109 by the gradient.

    python exact.py FOLDER NAME      the machine found for a task, printed, and its three tests
"""
import itertools, math, os, random, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from worlds import strict

READ = 3


def rpni(seqs, labs, cap):
    """seqs: stories of (extended) symbols; labs: the answer after 0..L symbols of each. The control: (delta, out),
    delta[(state, symbol)] = state, out[state] = answer; None when it needs more than cap states."""
    child, lab, depth = [{}], [labs[0][0]], [0]
    for w, ys in zip(seqs, labs):
        q = 0
        for x, y in zip(w, ys[1:]):
            n = child[q].get(x)
            if n is None:
                n = len(child)
                child[q][x] = n
                child.append({})
                lab.append(y)
                depth.append(depth[q] + 1)
            elif lab[n] != y:
                return None  # (the same story with two answers: the parts do not tell apart what the rule does)
            q = n
    rep = list(range(len(child)))

    def find(x):
        while rep[x] != x:
            x = rep[x]
        return x

    red, isred = [0], {0}
    while True:
        blue = {find(c) for r in red for c in child[r].values()} - isred
        if not blue:
            break
        b = min(blue, key=lambda n: (depth[n], n))
        for r in red:
            trail, todo, ok = [], [(r, b)], True
            while todo:
                x, y = todo.pop()
                x, y = find(x), find(y)
                if x == y:
                    continue
                if lab[x] != lab[y] or (x in isred and y in isred):
                    ok = False  # (two answers clash; or two states already kept apart would become one)
                    break
                if y in isred:
                    x, y = y, x
                rep[y] = x
                trail.append((y, None))
                for s, cy in child[y].items():
                    cx = child[x].get(s)
                    if cx is None:
                        child[x][s] = cy
                        trail.append((x, s))
                    else:
                        todo.append((cx, cy))
            if ok:
                break
            for x, s in reversed(trail):
                if s is None:
                    rep[x] = x
                else:
                    del child[x][s]
        else:
            red.append(b)
            isred.add(b)
            if len(red) > cap:
                return None
    idx = {r: i for i, r in enumerate(red)}
    delta = {(idx[r], s): idx[find(c)] for r in red for s, c in child[r].items()}
    return delta, [lab[r] for r in red]


def drive(w, kind, plan):
    """The story as the control sees it: at every symbol, (the symbol, the readings before, the readings after)."""
    out = []
    if kind == "none":
        return list(w)
    if kind == "counter":
        c = 0
        for x in w:
            b = min(c, READ)
            c = max(c + plan[x], 0)
            out.append((x, b, min(c, READ)))
    elif kind == "counters":
        c = [0, 0]
        for x in w:
            b = (min(c[0], READ), min(c[1], READ))
            c = [max(c[0] + plan[x][0], 0), max(c[1] + plan[x][1], 0)]
            out.append((x, b, min(c[0], READ), min(c[1], READ), (c[0] > c[1]) - (c[0] < c[1])))
    elif kind == "zero":
        sid, M, B, short = plan
        k, mode, c = len(sid), 0, [0] * len(B)
        for x in w:
            e = mode * k + sid[x]
            b = tuple(v == 0 for v in c)
            under = any(v == 0 and a[e] < 0 for v, a in zip(c, B))
            c = [max(v + a[e], 0) for v, a in zip(c, B)]
            # (the short reading: was something taken from an empty counter, is every counter at zero now; the long
            # one: which counters were at zero and which are. With six counters the long one has thousands of values)
            out.append((x, mode, under, not any(c)) if short else (x, mode, b, tuple(v == 0 for v in c)))
            mode = M[mode][sid[x]]
    else:
        tape, end = [], 0 if kind == "queue" else -1
        for x in w:
            b = tape[end] if tape else None
            if plan[x] == 1:
                tape.append(x)
            elif plan[x] == 2 and tape:
                tape.pop(end)
            out.append((x, b, tape[end] if tape else None))
    return out


def plans(kind, syms):
    k = len(syms)
    if kind == "none":
        yield {}
    elif kind == "counter":
        for acts in itertools.product((0, 1, -1), repeat=k):
            if 1 in acts and -1 in acts:
                yield dict(zip(syms, acts))
    elif kind == "counters":
        both = list(itertools.product((0, 1, -1), repeat=2))
        for acts in itertools.product(both, repeat=k):
            a, b = [x for x, _ in acts], [y for _, y in acts]
            if 1 in a and 1 in b and a < b:  # (each goes up; the two not the same, in one order)
                yield dict(zip(syms, acts))
    else:
        for acts in itertools.product((0, 1, 2), repeat=k):
            if 1 in acts and 2 in acts:
                yield dict(zip(syms, acts))


def price(machine, kind, syms):
    delta, out = machine[:2]
    if kind == "zero":
        _, M, B, _ = machine[2]
        return len(delta) * math.log2(max(len(out), 2)) + len(B) * len(B[0]) * math.log2(3) + (len(M) - 1) * len(M) * len(syms)
    bits = {"none": 0.0, "counter": math.log2(3), "counters": 2 * math.log2(3), "stack": math.log2(3), "queue": math.log2(3)}[kind]
    return len(delta) * math.log2(max(len(out), 2)) + len(syms) * bits


def zero_plans(data, syms, modes, top=6, part=600):
    """Plans of counters found from the answers, not gone through one by one. If some answer means 'every counter is
    at zero' (the brackets are all closed), then on every story with that answer what was added to a counter sums to
    nothing: the counter's actions are a whole-number vector, of -1, 0, +1, at right angles to the counts of the
    symbols of every such story. Those vectors are found by linear algebra; a symbol that never comes before such an
    answer (a forbidden one) moves nothing; a counter must also never be below zero on the way to such an answer; of
    the vectors left, the eight that touch the fewest symbols are taken, and every choice among them of as many as the
    answer leaves free is a plan. With modes = 2 an action may depend on a mode as well: one of two, switched by the
    symbols (inside quotes or outside); every way of switching is gone through. Yields (how many counters, how many symbols they
    touch, the plan), the plan being (the number of every symbol, the switching, the vectors)."""
    k, sid = len(syms), {x: i for i, x in enumerate(syms)}
    n = modes * k
    if n > (12 if modes == 1 else 10):
        return  # (3 ** n vectors are gone through, and with a mode 4 ** k ways of switching)
    data = data[:part]  # (a part of the stories is enough to find the vectors; every plan is then checked on all)
    labels = sorted({y for _, ys in data for y in ys})
    lid = {y: i for i, y in enumerate(labels)}
    B_, L = len(data), max(len(w) for w, _ in data)
    X = np.zeros((B_, L), dtype=np.int64)
    Y = np.full((B_, L), -1, dtype=np.int64)
    for i, (w, ys) in enumerate(data):
        X[i, :len(w)] = [sid[x] for x in w]
        Y[i, :len(w)] = [lid[y] for y in ys[1:]]
    A = np.array(list(itertools.product((-1, 0, 1), repeat=n)), dtype=np.int64)
    A = A[(A == 1).any(1) & (A == -1).any(1)]
    autos = [((0,) * k,)] if modes == 1 else [(b[:k], b[k:]) for b in itertools.product((0, 1), repeat=2 * k) if 1 in b[:k]]
    rows = np.arange(B_)
    for M in autos:
        Mt = np.array(M)
        E, mode = np.zeros((B_, L), dtype=np.int64), np.zeros(B_, dtype=np.int64)
        for t in range(L):
            E[:, t] = mode * k + X[:, t]
            mode = Mt[mode, X[:, t]]
        C = np.cumsum(np.eye(n, dtype=np.int64)[E], axis=1)  # (how many times each (mode, symbol) came, after every symbol)
        for l in range(len(labels)):
            at = Y == l
            if at.sum() < 20:
                continue
            U = np.unique(C[at], axis=0)
            seen = U.any(0)  # (a symbol that never comes before this answer: nothing is known of it, it moves nothing)
            _, sv, Vh = np.linalg.svd(U.astype(float), full_matrices=True)
            r = int((sv > 1e-8).sum())
            if r == 0 or r == int(seen.sum()):
                continue
            cand = A[(np.abs(A @ Vh[:r].T).max(1) < 1e-8) & ~(A[:, ~seen] != 0).any(1)]
            if not len(cand):
                continue
            last = np.where(at.any(1), L - 1 - at[:, ::-1].argmax(1), -1)  # (the last place of that answer in every story)
            before = np.arange(L)[None, :] <= last[:, None]
            good = [a for a in cand if not ((np.cumsum(a[E], axis=1) < 0) & before).any()]
            good.sort(key=lambda a: (int((a != 0).sum()), tuple(-a)))
            d, given = min(int(seen.sum()) - r, top), 0
            for basis in itertools.combinations(good[:8], d):  # (every choice of as many vectors as the answer leaves free)
                if given < 12 and np.linalg.matrix_rank(np.array(basis)) == d:
                    given += 1
                    yield d, int(sum((a != 0).sum() for a in basis)), (sid, tuple(tuple(m) for m in M), [tuple(int(v) for v in a) for a in basis])


def check(machine, kind, plan, words, labs):
    """Of stories with their answers: how many answers the machine is sure of, and how many of those are wrong."""
    delta, out = machine
    sure = wrong = total = 0
    for w, ys in zip(words, labs):
        q, ok = 0, True
        for x, y in zip(drive(w, kind, plan), ys[1:]):
            n = delta.get((q, x))
            if n is None:
                ok = False
                break
            q = n
            sure += 1
            wrong += out[q] != y
        total += len(w)
    return sure, wrong, total


def search(data, syms, kinds=("none", "counter", "stack", "queue", "counters", "zero", "zero2"), cap=16, screen=200, keep=24, most=7000, cut=2 / 3, log=None):
    """The machine of the lowest price that explains every story taught, (price, kind, plan, (delta, out)), among the
    plans that pass a check made on the taught stories alone: the control found from the shorter stories (up to two
    thirds of the longest) must not be wrong on any answer of the longer ones it is sure of, and must be sure of half
    of them. A control that merged what only looked alike (the depths of brackets beyond those it saw often) is caught
    here: the longer stories go deeper."""
    longest = max(len(w) for w, _ in data)
    near = [(w, ys) for w, ys in data if len(w) <= cut * longest]
    far = [(w, ys) for w, ys in data if len(w) > cut * longest]
    best = None
    for name in kinds:
        t0 = time.time()
        if name in ("zero", "zero2"):
            kind = "zero"
            cands = [p for _, _, p in sorted(zero_plans(data, syms, 1 if name == "zero" else 2), key=lambda c: c[:2])][:200]
            cands = [p + (short,) for p in cands for short in (True, False)]  # (each plan with both readings of its counters)
        else:
            kind = name
            cands = list(itertools.islice(plans(kind, syms), most + 1))
            if len(cands) > most:
                if log:
                    log(f"    {name}: more than {most} plans, not searched")
                continue
        short = []
        for plan in cands:  # (first on a part of the stories: a wrong plan needs more states than are allowed)
            m = rpni([drive(w, kind, plan) for w, _ in near[:screen]], [ys for _, ys in near[:screen]], cap)
            if m is not None:
                short.append((len(m[1]), len(m[0]), len(short), plan))
        found, passed = None, 0
        for _, _, _, plan in sorted(short, key=lambda c: c[:3])[:keep]:
            m = rpni([drive(w, kind, plan) for w, _ in near], [ys for _, ys in near], cap)
            if m is None:
                continue
            sure, wrong, total = check(m, kind, plan, [w for w, _ in far], [ys for _, ys in far])
            if wrong or 2 * sure < total:
                continue
            passed += 1
            m = rpni([drive(w, kind, plan) for w, _ in data], [ys for _, ys in data], cap)
            if m is not None and (found is None or price(m + (plan,), kind, syms) < found[0]):
                found = (price(m + (plan,), kind, syms), kind, plan, m)
        if log:
            log(f"    {name}: {len(cands)} plans, {len(short)} with a small control on {screen} stories, {passed} right on the longer stories, " +
                (f"the best: {len(found[3][1])} states, {len(found[3][0])} transitions, {found[0]:.0f} bits" if found else "none kept") +
                f" ({time.time() - t0:.0f} s)")
        if found and (best is None or found[0] < best[0]):
            best = found
    return best


def words(kind, plan, syms):
    """A plan said in words."""
    if kind == "none":
        return "no parts"
    if kind == "counter":
        return "a counter: " + ", ".join(f"{x} {plan[x]:+d}" for x in syms if plan[x])
    if kind == "counters":
        return "two counters: " + ", ".join(f"{x} ({plan[x][0]:+d}, {plan[x][1]:+d})" for x in syms if any(plan[x]))
    if kind == "zero":
        sid, M, B, short = plan
        k = len(syms)
        said = ["read as 'taken from an empty one' and 'all at zero'" if short else "read as which are at zero"]
        for a in B:
            said.append("a counter: " + ", ".join((f"{syms[e % k]} {a[e]:+d}" if len(M) == 1 else f"{syms[e % k]} in mode {e // k} {a[e]:+d}") for e in range(len(a)) if a[e]))
        if len(M) > 1:
            said.append("the mode: " + ", ".join(f"{syms[i]} takes {q} to {M[q][i]}" for q in range(len(M)) for i in range(k) if M[q][i] != q))
        return "; ".join(said)
    return ("a stack: " if kind == "stack" else "a queue: ") + ", ".join(f"{x} {('', 'in', 'out')[plan[x]]}" for x in syms if plan[x])


def run(machine, kind, plan, w):
    """The answer after the story, and whether every transition on the way was seen when taught."""
    delta, out = machine
    q, sure = 0, True
    for x in drive(w, kind, plan):
        n = delta.get((q, x))
        if n is None:
            sure = False  # (a step never taught: the control stays where it is, and says so)
        else:
            q = n
    return out[q], sure


def main():
    import argparse
    import dmcell  # (the stories and the tests are those of dmcell.py)
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("names", nargs="*")
    ap.add_argument("--stories", type=int, default=2000)
    ap.add_argument("--longest", type=int, default=24)
    ap.add_argument("--long", type=int, default=60)
    a = ap.parse_args()
    log = lambda *x: print(*x, flush=True)
    names = sorted(d for d in os.listdir(a.folder) if os.path.exists(os.path.join(a.folder, d, "family.py")))
    for name in [n for n in names if not a.names or n in a.names]:
        syms, rule = strict.load(os.path.join(a.folder, name, "family.py"))
        data = dmcell.stories(rule, syms, a.stories, a.longest, random.Random(7))
        log(f"{name}: {len(syms)} symbols, {len(data)} stories of up to {a.longest} symbols")
        best = search(data, syms, log=log)
        if best is None:
            log("  no machine found")
            continue
        bits, kind, plan, (delta, out) = best
        log(f"  the parts: {words(kind, plan, syms)}")
        log(f"  the control: {len(out)} states, {len(delta)} transitions, {bits:.0f} bits; it starts in state 0")
        for q in range(len(out)):
            log(f"    state {q} says {out[q]!r}")
            for (p, x), n in sorted(delta.items(), key=lambda kv: repr(kv[0])):
                if p == q:
                    log(f"      {x!r} -> {n}")
        short = {2: 14, 3: 9, 4: 8, 5: 7, 6: 7, 7: 6, 8: 6}.get(len(syms), 5)
        tests = {f"every story of up to {short} symbols": [(list(w), rule(w)) for n in range(1, short + 1) for w in itertools.product(syms, repeat=n)]}
        rs = random.Random(5)
        for L in (100, 500):
            tests[f"{a.long} stories of {L} symbols"] = [(w, rule(w)) for w in (strict.alive(rule, syms, L, rs) for _ in range(a.long))]
        for k, ws in tests.items():
            got = [run((delta, out), kind, plan, w) + (y,) for w, y in ws]
            log(f"  {k}: right {sum(g == y for g, _, y in got)} of {len(ws)}, sure of {sum(s for _, s, _ in got)}, wrong among the sure {sum(s and g != y for g, s, y in got)}")


if __name__ == "__main__":
    main()
