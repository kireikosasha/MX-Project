"""Intuition from dreams: a small network that reads stories with their answers and guesses the sketch of the program
behind them (stage 104).

Stage 103 found where the time of the search of a program goes: given the display, the moves of every symbol are
found in a second, and given the moves, the display; together they take minutes. A person does not search blindly
either: a glance at a few stories says 'this symbol puts one in, that one takes one out if there is any', and only
then is the rule checked. Here that glance is learnt, and learnt with no data from anyone: the learner dreams.

  - A dream is a random program of the language of progs.py, drawn from a prior that looks like the rules people
    write (most moves add or take one, a take is most often guarded by 'above 0', now and then a number is set, halved,
    or another number is added to it), run on random stories. Its numbers are put in one order (the number shown
    first, the others as the symbols first move them), the order the solver of progs.py looks for them in.
  - The network reads the stories of a dream with the answer after every symbol and is taught the sketch: how many
    numbers there are, and for every symbol and every number whether the symbol moves it and by which moves.
  - Given a rule it has never seen, the network says its sketch; the solver looks for a program within it first (a
    shape of progs.py whose unlikely moves are ruled out by assumptions), and, as before, everything heard is checked
    and the learner asks. When the sketch is wrong, nothing is lost but the time of that shape.

    python intuit.py dream --n 200000 --out dreams.npz       # dreams as arrays
    python intuit.py teach --data dreams.npz --out intuit.pt  # the network
    python intuit.py look --net intuit.pt FAMILY/family.py    # its sketch of a rule
"""
import argparse, importlib.util, itertools, random, sys, time
import numpy as np

import progs
from progs import Prog, atoms, terms, OPS

SMAX, KMAX, NOPS = 8, 4, len(OPS)
STORIES, LONGEST = 32, 10  # what the network reads: so many random stories of 1..LONGEST symbols, the answer after each
LONGS, LONGLEN = 4, 64  # and (stage 106) so many long ones of 30..LONGLEN symbols, as the solver hears long stories too
FIXP = 0.95  # a value of a number behind a step of a long story the network is this sure of is given to the solver
VMIN, VMAX = -8, 31  # numbers shown are read as one of these (or as beyond them)
NV = VMAX - VMIN + 4  # the classes of a number: beyond below, VMIN..VMAX, beyond above (0: no step)
WORDS = 8  # words shown are read by the order they first appear in, at most so many
# the prior of the moves: keep, +1, -1, =0, +2, -2, =1, //2, *2, +t, -t, =t, =2, +3, -3
PRIOR = np.array([0, 30, 22, 7, 5, 4, 4, 3, 2, 8, 5, 3, 3, 2, 2], float)
PRIOR /= PRIOR.sum()
TAKES = {2: ("> ", 0), 5: (">=", 2), 14: (">=", 3), 10: None}  # a move that takes, and the test that most often guards it
POOL = ["empty", "full", "open", "shut", "even", "ahead", "behind", "busy", "idle", "calm", "storm", "hot", "cold", "tie"]


def draw(rng, S):
    """A random program: (K, init, blocks, display) in plain form, before its numbers are put in order."""
    K = rng.choice([1, 2, 2, 3, 3, 3, 4, 4])
    blocks = []
    for a in range(S):
        if rng.random() < 0.06:
            blocks.append([])
            continue
        rows = []
        for b in range(1 if rng.random() < 0.6 else 2):
            ops = [0] * K
            for i in rng.sample(range(K), 1 if K == 1 or rng.random() < 0.6 else 2):
                ops[i] = int(rng.choices(range(NOPS), weights=PRIOR)[0])
            term = None
            if any(o in (9, 10, 11) for o in ops):
                i = next(i for i, o in enumerate(ops) if o in (9, 10, 11))
                others = [j for j in range(K) if j != i] or [i]
                term = (rng.choice(others),) if rng.random() < 0.85 or len(others) < 2 else tuple(sorted(rng.sample(others, 2)))
            tests = []
            for i, o in enumerate(ops):
                if o in TAKES and rng.random() < 0.75:
                    if o == 10 and term is not None and len(term) == 1 and term[0] != i:
                        tests.append((("<r", term[0], i) if term[0] < i else (">r", i, term[0])) if rng.random() < 0.5 else (">", i, 0))
                    elif o == 10:
                        tests.append((">", i, 0))
                    elif TAKES.get(o):
                        k, j = TAKES[o]
                        tests.append((k.strip(), i, j))
            if rng.random() < 0.2 and len(tests) < 2:
                i = rng.randrange(K)
                kind = rng.choice(["=", ">", ">=", "<r"])
                if kind == "<r" and K > 1:
                    j = rng.choice([j for j in range(K) if j != i])
                    tests.append(("<r", min(i, j), max(i, j)) if rng.random() < 0.5 else (">r", min(i, j), max(i, j)))
                else:
                    tests.append((kind if kind != "<r" else ">", i, 2 if kind == ">=" else 0))
            tests = list(dict.fromkeys(tests))[:2]
            neg = [rng.random() < 0.15 for _ in tests]
            rows.append((list(zip(tests, neg)), term, ops))
        if len(rows) == 2 and rng.random() < 0.7:  # (the second branch most often the else)
            rows[1] = ([], rows[1][1], rows[1][2])
        blocks.append(rows)
    init = [0 if rng.random() < 0.85 else rng.randint(1, 3) for _ in range(K)]
    moved = [i for i in range(K) if any(r[2][i] for rows in blocks for r in rows)] or [0]
    if rng.random() < 0.5:  # a number shown
        s = rng.choice(moved)
        coef = [0] * K
        coef[s] = 1
        if K > 1 and rng.random() < 0.12:
            coef[rng.choice([j for j in range(K) if j != s])] = rng.choice([1, -1])
        disp = ("num", coef)
    else:  # words, read off a table of one or two tests
        tests = []
        for _ in range(1 if rng.random() < 0.4 else 2):
            i = rng.choice(moved)
            if K > 1 and rng.random() < 0.35:
                j = rng.choice([j for j in range(K) if j != i])
                tests.append((rng.choice(["<r", "=r", ">r"]), min(i, j), max(i, j)))
            else:
                tests.append(rng.choice([("=", i, 0), (">", i, 0), (">=", i, 2), (">=", i, 3)]))
        tests = list(dict.fromkeys(tests))
        words = rng.sample(POOL, rng.randint(2, min(4, 2 ** len(tests) + 1)))
        cells = [rng.randrange(len(words)) for _ in range(2 ** len(tests))]
        disp = ("words", tests, cells, words)
    return K, init, blocks, disp


def order(K, blocks, disp):
    """The numbers in the order the solver looks for them in: the number shown first (when one is shown), the others
    as the symbols first move them, then the ones never moved."""
    first = {}
    for a, rows in enumerate(blocks):
        for b, (g, t, ops) in enumerate(rows):
            for i, o in enumerate(ops):
                if o and i not in first:
                    first[i] = a * 3 + b
    hint = disp[0] == "num" and sum(1 for c in disp[1] if c) == 1
    lead = [disp[1].index(1)] if hint else []
    rest = sorted((i for i in range(K) if i not in lead), key=lambda i: (first.get(i, 10 ** 6), i))
    return lead + rest, hint


def build(syms, K, init, blocks, disp):
    """The plain form put in order and made a Prog of progs.py."""
    perm, hint = order(K, blocks, disp)
    new = {old: n for n, old in enumerate(perm)}
    A, T = atoms(K), terms(K)
    ai = {x: k for k, (x, _) in enumerate(A)}
    ti = {x: k for k, (x, _) in enumerate(T)}

    def atom(t):
        k, i, j = t
        if k in ("<r", "=r", ">r"):
            i2, j2 = new[i], new[j]
            if i2 > j2:
                i2, j2, k = j2, i2, {"<r": ">r", ">r": "<r", "=r": "=r"}[k]
            return ai[(k, i2, j2)]
        return ai[(k, new[i], j)]

    def term(t):
        if t is None:
            return 0
        return ti[(new[t[0]],)] if len(t) == 1 else ti[tuple(sorted((new[t[0]], new[t[1]])))]
    bl = []
    for rows in blocks:
        out = []
        for g, t, ops in rows:
            o2 = [0] * K
            for i, o in enumerate(ops):
                o2[new[i]] = o
            out.append(([(atom(x), n) for x, n in g], term(t), o2))
        bl.append(out)
    init2 = [0] * K
    for i, v in enumerate(init):
        init2[new[i]] = v
    if disp[0] == "num":
        tmpls = ["\0"]
        c2 = [0] * K
        for i, c in enumerate(disp[1]):
            c2[new[i]] = c
        d = ("table", [], [0])
        coef = [[c2]]
    else:
        _, tests, cells, words = disp
        tmpls = sorted(set(words[c] for c in cells))
        idx = sorted(range(len(tests)), key=lambda q: atom(tests[q]))  # (the tests in the order of their index)
        tests2 = [atom(tests[q]) for q in idx]
        cells2 = []
        for c in range(2 ** len(tests)):
            old = sum(1 << idx[j] for j in range(len(tests)) if c >> j & 1)
            cells2.append(tmpls.index(words[cells[old]]))
        d = ("table", tests2, cells2)
        coef = [[] for _ in tmpls]
    return Prog(syms, K, init2, bl, d, tmpls, coef, 0, A, T), hint


def stories(rng, syms, n=STORIES, longest=LONGEST):
    return [[rng.choice(syms) for _ in range(rng.randint(1, longest))] for _ in range(n)]


def encode(syms, ws, answer):
    """What the network reads: for every story and every symbol, (the symbol, what is shown after it, the change). An
    array of shape (stories, longest + 1, 3): row 0 is the answer before any symbol."""
    return encode_shown(syms, ws, [[answer(w[:i]) for i in range(len(w) + 1)] for w in ws])


def encode_shown(syms, ws, shown, length=LONGEST, numeric=None, words=None):
    """(With numeric and words given, long stories are read as the short ones of the same rule were.)"""
    if numeric is None:
        numeric = all(y.lstrip("-").isdigit() for ys in shown for y in ys)
    words = {} if words is None else words
    x = np.zeros((len(ws), length + 1, 3), np.int16)
    for s, (w, ys) in enumerate(zip(ws, shown)):
        prev = None
        for i, y in enumerate(ys):
            if numeric:
                v = int(y)
                code = min(max(v, VMIN - 1), VMAX + 1) - VMIN + 2  # (1 .. VMAX - VMIN + 3)
                ch = 0 if prev is None else min(max(v - prev, -4), 4) + 5  # (1 .. 9)
                prev = v
            else:
                k = words.setdefault(y, len(words))
                code = min(k, WORDS - 1) + 1
                ch = 0 if prev is None else (1 if y == prev else 2)
                prev = y
            if i > length:
                break
            x[s, i, 0] = 0 if i == 0 else syms.index(w[i - 1]) + 1
            x[s, i, 1] = code
            x[s, i, 2] = ch
    encode_shown.words = words
    return x, numeric


def labels(m, S):
    """The sketch of a program: K, and for every symbol and number the moves it makes on it (in any branch)."""
    ops = np.zeros((SMAX, KMAX, NOPS), np.uint8)
    for a, rows in enumerate(m.blocks[:S]):
        for g, t, o in rows:
            for i, k in enumerate(o):
                if k:
                    ops[a, i, k] = 1
    used = [i for i in range(m.K) if ops[:, i].any() or m.init[i]]
    return len(used), ops


def behaviour(syms, K, init, blocks, disp, ws, base=None):
    """The answers after every symbol of every story; with base, only whether they are all the same as base (it stops
    at the first that is not)."""
    m, _ = build(syms, K, init, blocks, disp)
    out = []
    for s, w in enumerate(ws):
        v = m.init
        ys = [m.show(v)]
        for a in w:
            v = m.step(v, syms.index(a))
            ys.append(m.show(v))
            if base is not None and ys[-1] != base[s][len(ys) - 1]:
                return False
        out.append(ys)
    return True if base is not None else out


def prune(rng, syms, K, init, blocks, disp):
    """The moves that change nothing shown are taken out (stage 105): a dream is taught as the least program that
    behaves as it does on many stories (long random ones and runs of one symbol after another), so the network is
    never asked for a move no story could show. About half of the numbers a random program moves and does not show
    are never read: before this they were lessons of pure noise."""
    ws = stories(rng, syms, 40, 16) + [[a] * rng.randint(2, 7) + [b] * rng.randint(2, 7) for a in syms for b in syms]
    base = behaviour(syms, K, init, blocks, disp, ws)

    def without(cells):
        return [[(g, t, [0 if (a, b, i) in cells else o for i, o in enumerate(ops)]) for b, (g, t, ops) in enumerate(rows)]
                for a, rows in enumerate(blocks)]
    for i in range(K):
        cells = {(a, b, i) for a, rows in enumerate(blocks) for b, (_, _, ops) in enumerate(rows) if ops[i]}
        if cells and behaviour(syms, K, init, without(cells), disp, ws, base):
            blocks = without(cells)
    for a, rows in enumerate(blocks):
        for b, (_, _, ops) in enumerate(rows):
            for i, o in enumerate(ops):
                if o and behaviour(syms, K, init, without({(a, b, i)}), disp, ws, base):
                    blocks = without({(a, b, i)})
    return blocks


CLEAN = True  # (stage 105: dreams taught as their least program)


def terms_of(m, S):
    """What a move with a term takes (stage 108): for every symbol and number moved by adding, taking or setting a
    term, the numbers the term reads (two of them for the smaller of two, and then the last place set too)."""
    tm = np.zeros((SMAX, KMAX, KMAX + 1), np.uint8)
    for a, rows in enumerate(m.blocks[:S]):
        for g, t, o in rows:
            for i, k in enumerate(o):
                if k in progs.WITH_T:
                    tt = m.T[t]
                    for j in tt:
                        tm[a, i, j] = 1
                    if len(tt) == 2:
                        tm[a, i, KMAX] = 1
    return tm


def dream(rng, tries=50):
    """One dream: (the stories read, numeric, K, moves), or None."""
    for _ in range(tries):
        S = rng.randint(2, 6)
        syms = [f"s{i}" for i in range(S)]
        K, init, blocks, disp = draw(rng, S)
        if CLEAN:
            blocks = prune(rng, syms, K, init, blocks, disp)
        m, hint = build(syms, K, init, blocks, disp)
        ans = lambda w: m.run(list(w))
        test = [[rng.choice(syms) for _ in range(20)] for _ in range(30)]
        if len({ans(w) for w in test}) < 2:
            continue
        if any(len(ans(w)) > 12 for w in test):
            continue
        ws = stories(rng, syms)
        x, numeric = encode(syms, ws, ans)
        words = encode_shown.words
        k, ops = labels(m, S)
        wl = [[rng.choice(syms) for _ in range(rng.randint(30, LONGLEN))] for _ in range(LONGS)]
        shown = []
        for w in wl:  # (stepped, not run from the start for every beginning)
            v = m.init
            ys = [m.show(v)]
            for a in w:
                v = m.step(v, syms.index(a))
                ys.append(m.show(v))
            shown.append(ys)
        xl, _ = encode_shown(syms, wl, shown, LONGLEN, numeric, words)
        return x, numeric, k, ops, hint, m, trace(m, syms, ws), xl, trace(m, syms, wl, LONGLEN), terms_of(m, S)
    return None


def code(v):
    return min(max(v, VMIN - 1), VMAX + 1) - VMIN + 2


def trace(m, syms, ws, length=LONGEST):
    """The numbers of the program (in their order) before and after every symbol of every story, as classes."""
    tr = np.zeros((len(ws), length + 1, KMAX), np.int8)
    for s, w in enumerate(ws):
        v = m.init
        tr[s, :len(w) + 1, m.K:] = code(0)  # (a number the program does not keep stays 0, as the solver sees it)
        tr[s, 0, :m.K] = [code(x) for x in v]
        for i, a in enumerate(w):
            v = m.step(v, syms.index(a))
            tr[s, i + 1, :m.K] = [code(x) for x in v]
    return tr


def make(n, seed, out):
    rng = random.Random(seed)
    X = np.zeros((n, STORIES, LONGEST + 1, 3), np.int16)
    NUM = np.zeros(n, np.uint8)
    KS = np.zeros(n, np.uint8)
    OPSA = np.zeros((n, SMAX, KMAX, NOPS), np.uint8)
    TR = np.zeros((n, STORIES, LONGEST + 1, KMAX), np.int8)
    XL = np.zeros((n, LONGS, LONGLEN + 1, 3), np.int16)
    TRL = np.zeros((n, LONGS, LONGLEN + 1, KMAX), np.int8)
    TM = np.zeros((n, SMAX, KMAX, KMAX + 1), np.uint8)
    t0, i = time.time(), 0
    while i < n:
        d = dream(rng)
        if d is None:
            continue
        X[i], NUM[i], KS[i], OPSA[i], TR[i], XL[i], TRL[i], TM[i] = d[0], d[1], d[2], d[3], d[6], d[7], d[8], d[9]
        i += 1
        if i % 20000 == 0:
            print(i, f"{time.time() - t0:.0f} s", flush=True)
    np.savez_compressed(out, x=X, num=NUM, k=KS, ops=OPSA, tr=TR, xl=XL, trl=TRL, tm=TM)


def network(h=96, kind="once"):
    import torch
    import torch.nn as nn

    class Intuit(nn.Module):
        """Every story read by a GRU; every step where symbol a is read gives the states before and after it and the
        change shown; these are averaged per symbol over all stories (so every symbol is read the same way, whatever
        its name), joined with the whole, and one head says, for every number, the moves the symbol makes on it."""

        def __init__(self):
            super().__init__()
            self.sym = nn.Embedding(SMAX + 1, 24)
            self.num = nn.Embedding(VMAX - VMIN + 4, 24)
            self.word = nn.Embedding(WORDS + 1, 24)
            self.ch = nn.Embedding(20, 16)
            self.gru = nn.GRU(24 + 24 + 16, h, batch_first=True)
            self.step = nn.Sequential(nn.Linear(2 * h + 16 + 24, h), nn.ReLU())
            self.whole = nn.Sequential(nn.Linear(2 * h, h), nn.ReLU())
            self.head = nn.Sequential(nn.Linear(3 * h, 2 * h), nn.ReLU(), nn.Linear(2 * h, KMAX * NOPS))
            self.k = nn.Linear(h, KMAX)
            self.trace = nn.Sequential(nn.Linear(2 * h, 2 * h), nn.ReLU(), nn.Linear(2 * h, KMAX * NV))

        def forward(self, x, numeric):
            B, N, L, _ = x.shape
            x = x.long()
            num = numeric.long().view(B, 1, 1).expand(B, N, L)
            nm = num.unsqueeze(-1).float()
            val = self.num(x[..., 1]) * nm + self.word(x[..., 1].clamp(max=WORDS)) * (1 - nm)
            ch = self.ch(x[..., 2] + 10 * (1 - num))
            sy = self.sym(x[..., 0])
            seq = torch.cat([sy, val, ch], -1).view(B * N, L, -1)
            hs, _ = self.gru(seq)
            hs = hs.view(B, N, L, -1)
            prev = torch.cat([torch.zeros_like(hs[:, :, :1]), hs[:, :, :-1]], 2)
            f = self.step(torch.cat([prev, hs, ch, val], -1))  # (B, N, L, h)
            occ = torch.nn.functional.one_hot(x[..., 0], SMAX + 1)[..., 1:].float()  # (B, N, L, SMAX)
            per = torch.einsum("bnls,bnlh->bsh", occ, f) / occ.sum((1, 2)).clamp(min=1).unsqueeze(-1)
            valid = (x[..., 0] > 0).float().unsqueeze(-1)
            whole = self.whole(torch.cat([(f * valid).sum((1, 2)) / valid.sum((1, 2)).clamp(min=1),
                                          hs[:, :, -1].mean(1)], -1))  # (B, h)
            ops = self.head(torch.cat([per, f.new_zeros(per.shape) + whole.unsqueeze(1), per * whole.unsqueeze(1)], -1))
            tr = self.trace(torch.cat([hs, whole.view(B, 1, 1, -1).expand(B, N, L, whole.shape[-1])], -1))
            return ops.view(B, SMAX, KMAX, NOPS), self.k(whole), tr.view(B, N, L, KMAX, NV)

    class Twice(nn.Module):
        """Stage 105: every story is read both ways, so a step knows what came of it later (a symbol that moves a
        number nobody sees is known only by what other symbols do after it); then read again with the whole in mind
        (the first guess of the program), as a person rereads the stories once a rule has occurred to them. The
        numbers behind a step are said from both sides of it."""

        def __init__(self):
            super().__init__()
            self.sym = nn.Embedding(SMAX + 1, 24)
            self.num = nn.Embedding(VMAX - VMIN + 4, 24)
            self.word = nn.Embedding(WORDS + 1, 24)
            self.ch = nn.Embedding(20, 16)
            self.gru1 = nn.GRU(64, h, batch_first=True, bidirectional=True)
            self.step1 = nn.Sequential(nn.Linear(3 * h + 40, h), nn.ReLU())
            self.whole1 = nn.Sequential(nn.Linear(h + 2 * h, h), nn.ReLU())
            self.hint = nn.Linear(h, 32)
            self.gru2 = nn.GRU(64 + 32 + h, h, batch_first=True, bidirectional=True)
            self.step2 = nn.Sequential(nn.Linear(3 * h + 40, h), nn.ReLU())
            self.whole2 = nn.Sequential(nn.Linear(h + 2 * h + h, h), nn.ReLU())
            self.head = nn.Sequential(nn.Linear(3 * h, 2 * h), nn.ReLU(), nn.Linear(2 * h, KMAX * NOPS))
            self.k = nn.Linear(h, KMAX)
            self.trace = nn.Sequential(nn.Linear(3 * h, 2 * h), nn.ReLU(), nn.Linear(2 * h, KMAX * NV))

        def read(self, gru, step, inp, ch, val, B, N, L):
            hs, _ = gru(inp.view(B * N, L, -1))
            hs = hs.view(B, N, L, 2, -1)
            fw, bw = hs[..., 0, :], hs[..., 1, :]
            prev = torch.cat([torch.zeros_like(fw[:, :, :1]), fw[:, :, :-1]], 2)
            later = torch.cat([bw[:, :, 1:], torch.zeros_like(bw[:, :, :1])], 2)  # (what came after this step)
            return fw, later, step(torch.cat([prev, fw, later, ch, val], -1))

        def embed(self, x, numeric):
            B, N, L, _ = x.shape
            x = x.long()
            num = numeric.long().view(B, 1, 1).expand(B, N, L)
            nm = num.unsqueeze(-1).float()
            val = self.num(x[..., 1]) * nm + self.word(x[..., 1].clamp(max=WORDS)) * (1 - nm)
            ch = self.ch(x[..., 2] + 10 * (1 - num))
            sy = self.sym(x[..., 0])
            occ = torch.nn.functional.one_hot(x[..., 0], SMAX + 1)[..., 1:].float()  # (B, N, L, SMAX)
            return torch.cat([sy, val, ch], -1), ch, val, occ, (x[..., 0] > 0).float().unsqueeze(-1)

        def forward(self, x, numeric, xl=None):
            """With xl (stage 106), long stories are read too: every step of them counts for its symbol as the steps
            of the short ones do, and the numbers behind every step of them are said."""
            B = x.shape[0]
            parts = [self.embed(x, numeric)] + ([self.embed(xl, numeric)] if xl is not None else [])
            cnt = sum(p[3].sum((1, 2)) for p in parts).clamp(min=1).unsqueeze(-1)
            nv = sum(p[4].sum((1, 2)) for p in parts).clamp(min=1)
            whole = None
            for gru, step, ws in ((self.gru1, self.step1, self.whole1), (self.gru2, self.step2, self.whole2)):
                outs = []
                for seq, ch, val, occ, valid in parts:
                    _, N, L, _ = seq.shape
                    if whole is not None:  # (the second reading: every step also sees the first guess of the whole and
                        mine = torch.einsum("bnls,bsh->bnlh", occ, per)  # of its own symbol)
                        seq = torch.cat([seq, self.hint(whole).view(B, 1, 1, -1).expand(B, N, L, 32), mine], -1)
                    outs.append(self.read(gru, step, seq, ch, val, B, N, L))
                per = sum(torch.einsum("bnls,bnlh->bsh", p[3], o[2]) for p, o in zip(parts, outs)) / cnt
                mean = sum((o[2] * p[4]).sum((1, 2)) for p, o in zip(parts, outs)) / nv
                fw, later = outs[0][0], outs[0][1]
                summ = [mean, fw[:, :, -1].mean(1), later[:, :, 0].mean(1)] + ([whole] if whole is not None else [])
                whole = ws(torch.cat(summ, -1))
            f = outs[0][2]
            ops = self.head(torch.cat([per, f.new_zeros(per.shape) + whole.unsqueeze(1), per * whole.unsqueeze(1)], -1))
            trs = []
            for o in outs:
                fw, later, f = o
                _, N, L, _ = fw.shape
                trs.append(self.trace(torch.cat([fw, later, whole.view(B, 1, 1, -1).expand(B, N, L, whole.shape[-1])], -1)).view(B, N, L, KMAX, NV))
            out = (ops.view(B, SMAX, KMAX, NOPS), self.k(whole), trs[0])
            return out + (trs[1],) if xl is not None else out

    return Twice() if kind == "twice" else Intuit()


def load(path):
    import torch
    d = torch.load(path, map_location="cpu")
    net = network(d["h"], d.get("kind", "once"))
    net.load_state_dict(d["state"])
    net.eval()
    return net


def heard_stories(H, rng, n=STORIES):
    """Stories out of what was heard (parts.Heard): beginnings of at most LONGEST symbols, the deeper the likelier,
    with what was shown before and after every symbol."""
    dep = [0] * len(H.parent)
    for i in range(1, len(H.parent)):
        dep[i] = dep[H.parent[i]] + 1
    nodes = [i for i in range(1, len(H.parent)) if dep[i] <= LONGEST]
    pick = rng.choices(nodes, weights=[dep[i] for i in nodes], k=n)
    ws, shown = [], []
    for i in pick:
        path = []
        while i:
            path.append(i)
            i = H.parent[i]
        path.reverse()
        ws.append([H.syms[H.sym[j]] for j in path])
        shown.append([H.shown[0]] + [H.shown[j] for j in path])
    return ws, shown


def long_heard(H, n=10, least=30):
    """The long stories heard (to the deepest ends of at least `least` symbols), cut at LONGLEN: the stories, what was
    shown along them, and their nodes."""
    dep = [0] * len(H.parent)
    for i in range(1, len(H.parent)):
        dep[i] = dep[H.parent[i]] + 1
    kids = set(H.parent[1:])
    ends = sorted((i for i in range(1, len(H.parent)) if i not in kids and dep[i] >= least), key=lambda i: -dep[i])[:n]
    ws, shown, nodes = [], [], []
    for i in ends:
        path = []
        while i:
            path.append(i)
            i = H.parent[i]
        path = path[::-1][:LONGLEN]
        ws.append([H.syms[H.sym[j]] for j in path])
        shown.append([H.shown[0]] + [H.shown[j] for j in path])
        nodes.append([0] + path)
    return ws, shown, nodes


def sketch(net, H, rng, looks=6, keep=0.2):
    """The sketch the network says of what was heard, averaged over a few draws of stories: the chance of every move
    of every symbol on every number (in the order of the numbers of the solver), and the numbers it likely needs."""
    import torch
    syms = list(H.syms)
    if len(syms) > SMAX:
        return None
    xs, nums, xls = [], [], []
    wl, sl, nl = long_heard(H) if getattr(net, "embed", None) else ([], [], [])
    for _ in range(looks):
        ws, shown = heard_stories(H, rng)
        x, numeric = encode_shown(syms, ws, shown)
        xs.append(x)
        nums.append(numeric)
        if wl:
            xls.append(encode_shown(syms, wl, sl, LONGLEN, numeric, encode_shown.words)[0])
    with torch.no_grad():
        if wl:  # (stage 106: the long stories heard are read too, and the numbers behind their steps are said)
            po, pk, _, ptl = net(torch.from_numpy(np.stack(xs)), torch.tensor(nums, dtype=torch.uint8), torch.from_numpy(np.stack(xls)))
        else:
            po, pk, _ = net(torch.from_numpy(np.stack(xs)), torch.tensor(nums, dtype=torch.uint8))
    p = torch.sigmoid(po).mean(0).numpy()
    q = torch.softmax(pk, -1).mean(0).numpy()
    Ks = [int(k) + 1 for k in np.argsort(-q) if q[k] >= keep][:2] or [int(q.argmax()) + 1]
    order = canonical(p, sum(nums) * 2 > len(nums))  # (the numbers of the network have no names: the solver's order)
    tr = {n: {order.index(i): v for i, v in d.items()} for n, d in traces(net, H, rng).items()}
    fix = {}
    if wl:  # (the values it is sure of, FIXP or more, become known values within the sketch: a wrong one costs the
        pr = torch.softmax(ptl, -1).mean(0).numpy()  # sketch shape only)
        numeric = sum(nums) * 2 > len(nums)
        for s_, nodes in enumerate(nl):
            for t, n in enumerate(nodes):
                for i in range(1 if numeric else 0, KMAX):
                    c = int(pr[s_, t, i].argmax())
                    if pr[s_, t, i, c] >= FIXP and 1 < c < NV - 1:
                        fix.setdefault(n, {})[order.index(i)] = c + VMIN - 2
    return {"ops": p[:, order], "K": Ks, "pK": q, "trace": tr, "fix": fix}


def traces(net, H, rng, deep=4, sure=0.5):
    """The numbers the network imagines behind the beginnings heard of at most deep symbols: node -> {number: value}
    for the values it gives at least sure (read with random company, as it was taught)."""
    import torch
    syms = list(H.syms)
    dep = [0] * len(H.parent)
    kids = set(H.parent[1:])
    for i in range(1, len(H.parent)):
        dep[i] = dep[H.parent[i]] + 1
    ends = [i for i in range(1, len(H.parent)) if dep[i] == deep or (dep[i] < deep and i not in kids)]
    out = {}
    rng.shuffle(ends)
    for b in range(0, len(ends), STORIES):
        part = ends[b:b + STORIES]
        ws, shown, paths = [], [], []
        for i in part:
            path = []
            while i:
                path.append(i)
                i = H.parent[i]
            path.reverse()
            paths.append([0] + path)
            ws.append([H.syms[H.sym[j]] for j in path])
            shown.append([H.shown[0]] + [H.shown[j] for j in path])
        x, numeric = encode_shown(syms, ws, shown)
        with torch.no_grad():
            _, _, pt = net(torch.from_numpy(x[None]), torch.tensor([numeric], dtype=torch.uint8))
        pr = torch.softmax(pt[0], -1).numpy()
        for s, path in enumerate(paths):
            for t, n in enumerate(path):
                for i in range(KMAX):
                    out.setdefault(n, {}).setdefault(i, []).append(pr[s, t, i])
    res = {}
    for n, d in out.items():
        for i, ps in d.items():
            p = np.mean(ps, 0)
            if p.max() >= sure:
                res.setdefault(n, {})[i] = int(p.argmax()) + VMIN - 2
    return res


def load_data(paths):
    parts = [np.load(p) for p in paths]
    return {k: np.concatenate([q[k] for q in parts]) for k in ("x", "num", "k", "ops", "tr", "xl", "trl", "tm") if k in parts[0]}


def teach(paths, out, epochs=3, batch=64, lr=1e-3, h=96, log=print, seconds=None, device="cpu", kind="once"):
    import torch
    torch.manual_seed(0)
    d = load_data(paths)
    n = len(d["k"])
    val = np.arange(n - 2000, n)
    tr = np.arange(n - 2000)
    net = network(h, kind).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    bce = torch.nn.BCEWithLogitsLoss(reduction="none")
    t0 = time.time()
    steps = epochs * (len(tr) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    rng = np.random.default_rng(0)

    def run(idx, train):
        x = torch.from_numpy(d["x"][idx]).to(device)
        num = torch.from_numpy(d["num"][idx]).to(device)
        ops = torch.from_numpy(d["ops"][idx]).float().to(device)
        k = torch.from_numpy(d["k"][idx]).long().to(device) - 1
        S = torch.from_numpy((d["x"][idx][..., 0].max((1, 2)))).long().to(device)  # symbols present
        long = "xl" in d and kind == "twice"
        if long:  # (stage 106: the long stories too, and the numbers behind every step of them)
            xl = torch.from_numpy(d["xl"][idx]).to(device)
            po, pk, pt, ptl = net(x, num, xl)
            trl = torch.from_numpy(d["trl"][idx]).long().to(device)
            validl = ((xl[..., 0] > 0) | (torch.arange(xl.shape[2], device=device).view(1, 1, -1) == 0)).float()
        else:
            po, pk, pt = net(x, num)
        mask = (torch.arange(SMAX, device=device).view(1, SMAX) < S.view(-1, 1)).float().view(-1, SMAX, 1, 1)
        if "tr" in d:  # (the numbers not shown have no names of their own: the lesson is given in the order of them
            tr = torch.from_numpy(d["tr"][idx]).long().to(device)  # that fits the network best, as DETR does)
            valid = ((x[..., 0] > 0) | (torch.arange(x.shape[2], device=device).view(1, 1, -1) == 0)).float()
            if long:
                ops, tr, trl = matched(po, pt, ops, tr, valid, mask, num, ptl, trl, validl)
            else:
                ops, tr = matched(po, pt, ops, tr, valid, mask, num)
        lo = (bce(po[..., 1:], ops[..., 1:]) * mask).sum() / mask.sum() / (NOPS - 1) / KMAX
        lk = torch.nn.functional.cross_entropy(pk, k)
        loss = lo + 0.3 * lk
        if "tr" in d:  # (stage 104, round two: the numbers behind every step, a lesson at every step)
            ce = torch.nn.functional.cross_entropy(pt.reshape(-1, NV), tr.view(-1), reduction="none").view(tr.shape)
            loss = loss + 0.5 * (ce * valid.unsqueeze(-1)).sum() / valid.sum() / KMAX
            if long:
                cl = torch.nn.functional.cross_entropy(ptl.reshape(-1, NV), trl.reshape(-1), reduction="none").view(trl.shape)
                loss = loss + 0.5 * (cl * validl.unsqueeze(-1)).sum() / validl.sum() / KMAX
        return loss, po, pk, ops
    step = 0
    for ep in range(epochs):
        perm = rng.permutation(tr)
        net.train()
        for b in range(0, len(perm) - batch + 1, batch):
            loss, _, _, _ = run(perm[b:b + batch], True)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            if step % 200 == 0:
                log(f"epoch {ep} step {step}/{steps} loss {loss.item():.4f} ({time.time() - t0:.0f} s)")
            if seconds and time.time() - t0 > seconds:
                break
        net.eval()
        with torch.no_grad():
            acc = evaluate(net, d, val, run)
        log(f"epoch {ep}: held out {acc}")
        torch.save({"state": {k: v.cpu() for k, v in net.state_dict().items()}, "h": h, "kind": kind}, out)
        if seconds and time.time() - t0 > seconds:
            break
    return net


PERMS = list(itertools.permutations(range(KMAX)))


def matched(po, pt, ops, tr, valid, mask, num, ptl=None, trl=None, validl=None):
    """The lessons with their numbers put in the order that costs the network least: of a rule that shows one number
    the first stays first (it has a name: the one shown), the others in any order."""
    import torch
    with torch.no_grad():
        bce = torch.nn.functional.binary_cross_entropy_with_logits
        B = po.shape[0]
        lo = po[..., 1:].unsqueeze(3)  # (B, S, Kp, 1, O)
        to = ops[..., 1:].unsqueeze(2)  # (B, S, 1, Kt, O)
        c_ops = (bce(lo.expand(-1, -1, -1, KMAX, -1), to.expand(-1, -1, KMAX, -1, -1), reduction="none") *
                 mask.unsqueeze(-1)).sum((1, 4))  # (B, Kp, Kt)
        lp = torch.log_softmax(pt, -1)  # (B, N, L, Kp, V)
        tt = tr.clamp(min=0)
        c_tr = -torch.stack([torch.gather(lp, -1, tt[..., j].unsqueeze(-1).unsqueeze(-1).expand(-1, -1, -1, KMAX, 1)).squeeze(-1)
                             for j in range(KMAX)], -1)  # (B, N, L, Kp, Kt)
        c_tr = (c_tr * valid.unsqueeze(-1).unsqueeze(-1)).sum((1, 2))
        if ptl is not None:  # (the long stories weigh in the order too)
            lp = torch.log_softmax(ptl, -1)
            tt = trl.clamp(min=0)
            cl = -torch.stack([torch.gather(lp, -1, tt[..., j].unsqueeze(-1).unsqueeze(-1).expand(-1, -1, -1, KMAX, 1)).squeeze(-1)
                               for j in range(KMAX)], -1)
            c_tr = c_tr + (cl * validl.unsqueeze(-1).unsqueeze(-1)).sum((1, 2))
        C = c_ops + 0.5 * c_tr
        P = torch.tensor(PERMS, device=po.device)  # (Q, K): prediction i is taught true number P[q, i]
        cost = C[:, torch.arange(KMAX, device=po.device).unsqueeze(0).expand(len(PERMS), -1), P].sum(-1)  # (B, Q)
        fixed = (P[:, 0] == 0).unsqueeze(0)
        cost = torch.where(num.bool().unsqueeze(1) & ~fixed, torch.full_like(cost, float("inf")), cost)
        best = P[cost.argmin(1)]  # (B, K)
    ops2 = torch.stack([ops[b][:, best[b]] for b in range(B)])
    tr2 = torch.stack([tr[b][..., best[b]] for b in range(B)])
    if trl is not None:
        return ops2, tr2, torch.stack([trl[b][..., best[b]] for b in range(B)])
    return ops2, tr2


def canonical(p, numeric):
    """The numbers of a sketch put in the order the solver looks for them in: the one shown first (when a number is
    shown), the others by the first symbol the network sees moving them."""
    touch = 1 - np.prod(1 - p[..., 1:], -1)  # (S, K)
    def first(i):
        hit = np.nonzero(touch[:, i] > 0.5)[0]
        return (hit[0] if len(hit) else 99, -touch[:, i].max())
    rest = sorted(range(1 if numeric else 0, KMAX), key=first)
    return ([0] if numeric else []) + rest


def evaluate(net, d, idx, run):
    """On held-out dreams: how often every touch (symbol moves number) is said right, and the whole sketch, and K."""
    import torch
    good_touch = whole = kk = 0
    tr_hit, tr_cnt = [0] * KMAX, [0] * KMAX
    for b in range(0, len(idx), 200):
        j = idx[b:b + 200]
        _, po, pk, opsm = run(j, False)
        if "tr" in d:
            xj = torch.from_numpy(d["x"][j]).to(po.device)
            nj = torch.from_numpy(d["num"][j]).to(po.device)
            pt = net(xj, nj, torch.from_numpy(d["xl"][j]).to(po.device))[2] if ("xl" in d and getattr(net, "embed", None)) else net(xj, nj)[2]
            vj = ((xj[..., 0] > 0) | (torch.arange(xj.shape[2], device=po.device).view(1, 1, -1) == 0)).float()
            Sj = torch.from_numpy(d["x"][j][..., 0].max((1, 2))).long().to(po.device)
            mj = (torch.arange(SMAX, device=po.device).view(1, SMAX) < Sj.view(-1, 1)).float().view(-1, SMAX, 1, 1)
            _, trm = matched(po, pt, torch.from_numpy(d["ops"][j]).float().to(po.device),
                             torch.from_numpy(d["tr"][j]).long().to(po.device), vj, mj, nj)
            guess = pt.argmax(-1).cpu().numpy()
            tr = trm.cpu().numpy()
            valid = (d["x"][j][..., 0] > 0)
            for i in range(KMAX):
                hit = (guess[..., i] == tr[..., i]) & valid & (tr[..., i] > 0)
                cnt = valid & (tr[..., i] > 0)
                tr_hit[i] += hit.sum()
                tr_cnt[i] += cnt.sum()
        p = torch.sigmoid(po[..., 1:]).cpu().numpy()
        t = opsm[..., 1:].cpu().numpy()
        S = d["x"][j][..., 0].max((1, 2))
        for q in range(len(j)):
            touch_p = (p[q, :S[q]] > 0.5).any(-1)
            touch_t = t[q, :S[q]].any(-1)
            good_touch += (touch_p == touch_t).mean()
            whole += ((p[q, :S[q]] > 0.5) == (t[q, :S[q]] > 0)).all()
        kk += (pk.argmax(-1).cpu().numpy() + 1 == d["k"][j]).sum()
    n = len(idx)
    out = {"touch": round(good_touch / n, 3), "sketch": round(whole / n, 3), "K": round(kk / n, 3)}
    if "tr" in d:
        out["numbers"] = [round(tr_hit[i] / max(1, tr_cnt[i]), 3) for i in range(KMAX)]
    return out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd")
    d = sub.add_parser("dream")
    d.add_argument("--n", type=int, default=1000)
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--out", default="dreams.npz")
    t = sub.add_parser("teach")
    t.add_argument("--data", nargs="+")
    t.add_argument("--out", default="intuit.pt")
    t.add_argument("--epochs", type=int, default=3)
    t.add_argument("--hidden", type=int, default=96)
    t.add_argument("--seconds", type=float, default=0)
    t.add_argument("--batch", type=int, default=64)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--device", default="cpu")
    t.add_argument("--kind", default="once", choices=["once", "twice"])
    a = ap.parse_args()
    if a.cmd == "dream":
        make(a.n, a.seed, a.out)
    elif a.cmd == "teach":
        teach(a.data, a.out, a.epochs, batch=a.batch, lr=a.lr, h=a.hidden, log=lambda *x: print(*x, flush=True),
              seconds=a.seconds or None, device=a.device, kind=a.kind)


if __name__ == "__main__":
    main()
