"""A rule as a short program over a few whole numbers, found by a solver of bit-vectors (stage 103).

lists.py says a machine as guarded commands, and its formulas hold a number as one variable for every value it may
take at every beginning (order encoding): a beginning of a hundred symbols makes the formulas a hundred times bigger,
and every new kind of step (half of it, the smaller of two, add what another holds) is a new table of values to write
out. The rules the authors write are short programs in Python over a few whole numbers: 'if bathers > 0: bathers -= 1',
'steam //= 2', 'score += multiplier', 'sold += min(rugs, buyers)'. Here a rule is looked for as such a program:

  - a few whole numbers (K at most 4), each starting at 0..3;
  - every symbol has a list of at most B branches, tried in order: the first whose guard holds is done, and when none
    holds nothing changes. A guard reads at most two tests (each may be negated): a number against 0..3, or two numbers
    against each other. A branch may name one term (a number, or the smaller of two), and moves every number by one
    line of whole arithmetic: keep it, add or take 1, 2 or 3, set it to 0, 1 or 2, halve it (rounded down), double it, add or
    take the term, or set it to the term. All of a branch reads the numbers as they were before the symbol;
  - what is shown is a list of guards too, each giving words with places for numbers; a place is filled by a sum of
    the numbers, each taken once, negated, or not at all.

Every part is paid for (a number kept 3, a test 2 or 3, a branch that moves something 1, a move 1 or 2, a term 1 or 3,
a start above 0 2) and the cheapest program that answers everything heard is looked for (minimum description length).
The numbers are written in the formulas as bit-vectors of W bits, so a step of any kind is a small circuit and a
beginning of any length costs the same per symbol. The solver (z3, bit-vectors) is given the short beginnings first
and, of a program found that answers something heard wrongly, the beginning up to its first wrong answer (as
guarded.py).

    python progs.py FAMILY/family.py [--minutes 10]
"""
import argparse, importlib.util, itertools, random, re, sys, time
import z3

W = 10  # bits of a number in the formulas (a number of the program itself is any whole number)
SLOT = re.compile(r"-?\d+")
NAMES = "abcd"
OPS = ("keep", "+1", "-1", "=0", "+2", "-2", "=1", "//2", "*2", "+t", "-t", "=t", "=2", "+3", "-3")
OPCOST = (0, 1, 1, 1, 2, 2, 2, 2, 2, 1, 1, 1, 2, 3, 3)  # (a move with the term also pays for the term)
KEEP = 3  # the price of a number kept
START = 2  # of a number that starts above 0
BRANCH = 1  # of a branch that moves something, and of every branch of the display
PW = 12  # bits of the price in the formulas
SHORT = 4  # beginnings of at most so many symbols are in the formulas from the start


def form(y):
    """'short 3' -> ('short \\0', [3])."""
    return SLOT.sub("\0", y), [int(x) for x in SLOT.findall(y)]


def atoms(K):
    """The tests: (kind, i, j): a number against a constant, or two numbers against each other; with their prices."""
    out = []
    for i in range(K):
        out += [(("=", i, 0), 2), ((">", i, 0), 2), (("<", i, 0), 2), ((">=", i, 2), 3), ((">=", i, 3), 3)]
    for i, j in itertools.combinations(range(K), 2):
        out += [(("<r", i, j), 3), (("=r", i, j), 3), ((">r", i, j), 3)]
    return out


def terms(K):
    """What a branch may name: a number (price 1) or the smaller of two (price 3)."""
    return [((i,), 1) for i in range(K)] + [((i, j), 3) for i, j in itertools.combinations(range(K), 2)]


def test(atom, v):
    k, i, j = atom
    a = v[i]
    if k == "=":
        return a == j
    if k == ">":
        return a > j
    if k == "<":
        return a < j
    if k == ">=":
        return a >= j
    b = v[j]
    return a < b if k == "<r" else a == b if k == "=r" else a > b


def say_test(atom, neg):
    k, i, j = atom
    k2 = {"=": "!=", ">": "<=", "<": ">=", ">=": "<", "<r": ">=", "=r": "!=", ">r": "<="}[k] if neg else k
    k2 = k2.rstrip("r")
    rhs = NAMES[j] if k.endswith("r") else str(j)
    return f"{NAMES[i]}{k2}{rhs}"


def move(op, x, t):
    return (x, x + 1, x - 1, 0, x + 2, x - 2, 1, x // 2, 2 * x, x + t, x - t, t, 2, x + 3, x - 3)[op]


class Prog:
    """A program found: init, blocks[a] = [(guard, term, ops)], disp = [(guard, template)], coef[template][slot][i]."""

    def __init__(self, syms, K, init, blocks, disp, tmpls, coef, price, A, T):
        self.syms, self.K, self.init, self.blocks, self.disp = list(syms), K, tuple(init), blocks, disp
        self.tmpls, self.coef, self.total, self.cost = tmpls, coef, price, price
        self.A, self.T = [x for x, _ in A], [x for x, _ in T]  # (the tests and terms, without their prices)
        self.sure, self.proved = False, True

    def __getstate__(self):  # (the solver's formulas are not kept with the program)
        return {k: v for k, v in self.__dict__.items() if k not in ("sk", "vals")}

    def price(self):
        """The price as the formulas count it (a check of what the solver said)."""
        A, T = dict(atoms(self.K)), dict(terms(self.K))
        used = [any(o[i] for a in self.blocks for _, _, o in a) or self.init[i] != 0 for i in range(self.K)]
        p = KEEP * sum(used) + START * sum(x != 0 for x in self.init)
        for rows in self.blocks:
            for g, term, ops in rows:
                p += sum(A[self.A[k]] for k, _ in g) + sum(OPCOST[o] for o in ops) + BRANCH * any(ops)
                p += T[self.T[term]] if any(o in (9, 10, 11) for o in ops) else 0
        for g, t in self.disp:
            p += sum(A[self.A[k]] for k, _ in g) + BRANCH * bool(g)
        return p + sum(bool(c) for t in self.coef for cs in t for c in cs)

    def show(self, v):
        for g, t in self.disp:
            if all(test(self.A[k], v) != neg for k, neg in g):
                y = self.tmpls[t]
                if "\0" not in y:
                    return y
                vals = [str(sum(c * x for c, x in zip(cs, v))) for cs in self.coef[t]]
                p = y.split("\0")
                return "".join(x + z for x, z in zip(p, vals + [""]))
        return self.tmpls[self.disp[-1][1]]

    def step(self, v, a):
        for g, term, ops in self.blocks[a]:
            if all(test(self.A[k], v) != neg for k, neg in g):
                tm = self.T[term]
                t = v[tm[0]] if len(tm) == 1 else min(v[tm[0]], v[tm[1]])
                return tuple(move(o, x, t) for o, x in zip(ops, v))
        return v

    def start(self):
        return (self.init, self.show(self.init))

    def next(self, state, a):
        v = self.step(state[0], a)
        y = self.show(v)
        return (v, y), y

    def run(self, w):
        v = self.init
        for s in w:
            v = self.step(v, self.syms.index(s))
        return self.show(v)

    def __str__(self):
        words = []
        for a, s in enumerate(self.syms):
            rows = []
            for g, term, ops in self.blocks[a]:
                tm = self.T[term]
                tn = NAMES[tm[0]] if len(tm) == 1 else f"min({NAMES[tm[0]]},{NAMES[tm[1]]})"
                ms = [f"{NAMES[i]}{OPS[o].replace('t', tn)}" for i, o in enumerate(ops) if o]
                cond = " and ".join(say_test(self.A[k], neg) for k, neg in g)
                rows.append((cond, ", ".join(ms) or "nothing"))
            while rows and rows[-1][1] == "nothing":
                rows.pop()
            if not rows:
                words.append(f"{s}: nothing")
            else:
                words.append(f"{s}: " + "; else ".join((f"if {c}: {m}" if c else m) for c, m in rows))
        sh = []
        for g, t in self.disp:
            y = self.tmpls[t]
            if "\0" in y:
                vals = ["{" + "+".join(("-" if c < 0 else "") + NAMES[i] for i, c in enumerate(cs) if c).replace("+-", "-") + "}"
                        for cs in self.coef[t]]
                p = y.split("\0")
                y = "".join(x + z for x, z in zip(p, vals + [""]))
            cond = " and ".join(say_test(self.A[k], neg) for k, neg in g)
            sh.append(f"if {cond}: {y!r}" if cond else repr(y))
        st = ", ".join(f"{NAMES[i]}={x}" for i, x in enumerate(self.init) if x)
        return (f"a program of {self.K} number{'s' * (self.K > 1)} (price {self.total}): " + " | ".join(words) +
                " | shown: " + "; else ".join(sh) + (f" | start {st}" if st else ""))


class Sketch:
    """The formulas of one shape (K numbers, B branches a symbol, D branches of the display), kept and grown."""

    def __init__(self, H, K, B, D, tmpls):
        self.H, self.K, self.B, self.D = H, K, B, D
        self.tmpls = tmpls
        self.A, self.T = atoms(K), terms(K)
        nA, nT, S = len(self.A), len(self.T), len(H.syms)
        self.s = z3.Solver()
        bv = lambda n, w: z3.BitVec(n, w)
        self.wa = max(1, (nA + 1).bit_length())
        self.init = [bv(f"i{i}", W) for i in range(K)]
        cost = []
        c = lambda k: z3.BitVecVal(k, PW)
        pay = lambda cond, k: z3.If(cond, c(k), c(0))
        for x in self.init:
            self.s.add(z3.ULE(x, 3))
            cost.append(pay(x != 0, START))
        # guards: g[a][b][s] = (selector of the test: 0 for none, else 1 + its index; negated)
        self.g = [[[(bv(f"g{a}_{b}_{s}", self.wa), z3.Bool(f"n{a}_{b}_{s}")) for s in range(2)] for b in range(B)]
                  for a in range(S)]
        self.t = [[bv(f"t{a}_{b}", max(1, nT.bit_length())) for b in range(B)] for a in range(S)]
        self.o = [[[bv(f"o{a}_{b}_{i}", 4) for i in range(K)] for b in range(B)] for a in range(S)]
        self.dg = [[(bv(f"dg{d}_{s}", self.wa), z3.Bool(f"dn{d}_{s}")) for s in range(2)] for d in range(D)]
        self.dt = [bv(f"dt{d}", max(1, len(tmpls).bit_length())) for d in range(D)]
        nslots = [y.count("\0") for y in tmpls]
        self.cp = [[[z3.Bool(f"cp{t}_{s}_{i}") for i in range(K)] for s in range(nslots[t])] for t in range(len(tmpls))]
        self.cn = [[[z3.Bool(f"cn{t}_{s}_{i}") for i in range(K)] for s in range(nslots[t])] for t in range(len(tmpls))]
        acost = [0] + [c for _, c in self.A]
        tcost = [c for _, c in self.T]

        def guard_cost(sel):
            return z3.Sum([pay(sel == k, acost[k]) for k in range(1, nA + 1)])
        for a in range(S):
            for b in range(B):
                for sel, neg in self.g[a][b]:
                    self.s.add(z3.ULE(sel, nA))
                    self.s.add(z3.Implies(sel == 0, z3.Not(neg)))
                    cost.append(guard_cost(sel))
                self.s.add(z3.ULT(self.t[a][b], nT))
                any_t = z3.Or([z3.Or(o == 9, o == 10, o == 11) for o in self.o[a][b]])
                cost.append(z3.If(any_t, z3.Sum([pay(self.t[a][b] == k, tcost[k]) for k in range(nT)]), c(0)))
                for o in self.o[a][b]:
                    self.s.add(z3.ULT(o, len(OPS)))
                    cost.append(z3.Sum([pay(o == k, OPCOST[k]) for k in range(1, len(OPS))]))
                cost.append(pay(z3.Or([o != 0 for o in self.o[a][b]]), BRANCH))
                # (symmetry: the second test of a guard only when the first is there; the first ordered below it)
                (s1, _), (s2, _) = self.g[a][b]
                self.s.add(z3.Implies(s1 == 0, s2 == 0))
                self.s.add(z3.Implies(s2 != 0, z3.ULT(s1, s2)))
                self.s.add(z3.Implies(z3.Not(any_t), self.t[a][b] == 0))
                if b:  # (after a branch that holds always nothing is done: those after it are left as they are)
                    q1 = self.g[a][b - 1][0][0]
                    self.s.add(z3.Implies(q1 == 0, z3.And(s1 == 0, z3.And([o == 0 for o in self.o[a][b]]))))
        for d in range(D):
            for sel, neg in self.dg[d]:
                self.s.add(z3.ULE(sel, nA))
                self.s.add(z3.Implies(sel == 0, z3.Not(neg)))
                cost.append(guard_cost(sel))
            (s1, _), (s2, _) = self.dg[d]
            self.s.add(z3.Implies(s1 == 0, s2 == 0))
            self.s.add(z3.Implies(s2 != 0, z3.ULT(s1, s2)))
            self.s.add(z3.ULT(self.dt[d], len(tmpls)))
            cost.append(pay(s1 != 0, BRANCH))
            if d:  # (after a branch that holds always nothing is read: those after it are left as they are)
                p1 = self.dg[d - 1][0][0]
                self.s.add(z3.Implies(p1 == 0, z3.And(s1 == 0, self.dt[d] == 0)))
        for sel, _ in self.dg[D - 1]:
            self.s.add(sel == 0)  # (the last branch of the display holds always)
        for t in range(len(tmpls)):
            for s in range(nslots[t]):
                for i in range(K):
                    self.s.add(z3.Not(z3.And(self.cp[t][s][i], self.cn[t][s][i])))
                    cost.append(pay(z3.Or(self.cp[t][s][i], self.cn[t][s][i]), 1))
        # numbers kept: one that nothing moves, tests, names or shows is not paid for; kept ones come first
        self.used = []
        for i in range(K):
            refs = [self.init[i] != 0]
            for a in range(S):
                for b in range(B):
                    refs.append(self.o[a][b][i] != 0)
            self.used.append(z3.Or(refs))
            cost.append(pay(self.used[-1], KEEP))
        for i in range(1, K):
            self.s.add(z3.Implies(self.used[i], self.used[i - 1]))
        self.price = z3.Sum(cost)
        self.st = {}  # node -> list of K bit-vectors
        self.done = set()
        self.st[0] = self.init
        self._shown(0)

    def _atoms(self, v):
        out = []
        for (k, i, j), _ in self.A:
            a = v[i]
            if k == "=":
                out.append(a == j)
            elif k == ">":
                out.append(a > j)
            elif k == "<":
                out.append(a < j)
            elif k == ">=":
                out.append(a >= j)
            else:
                b = v[j]
                out.append(a < b if k == "<r" else a == b if k == "=r" else a > b)
        return out

    def _guard(self, g, at):
        def one(sel, neg):
            e = z3.BoolVal(True)
            for k in range(len(at), 0, -1):
                e = z3.If(sel == k, z3.Xor(at[k - 1], neg), e)
            return e
        return z3.And(one(*g[0]), one(*g[1]))

    def _shown(self, n):
        v = self.st[n]
        at = self._atoms(v)
        tmpl, nums = form(self.H.shown[n])
        t = self.tmpls.index(tmpl)
        e = None
        for d in range(self.D - 1, -1, -1):
            e = self.dt[d] if e is None else z3.If(self._guard(self.dg[d], at), self.dt[d], e)
        self.s.add(e == t)
        for s, x in enumerate(nums):
            val = z3.Sum([z3.If(self.cp[t][s][i], v[i], z3.If(self.cn[t][s][i], -v[i], z3.BitVecVal(0, W)))
                          for i in range(self.K)])
            self.s.add(val == x)
        self._at = getattr(self, "_at", {})
        self._at[n] = at

    def add(self, nodes):
        """The beginnings of nodes (each with all before it) put in the formulas."""
        H = self.H
        for n in sorted(nodes, key=lambda n: self.depth(n)):
            path = []
            while n not in self.st:
                path.append(n)
                n = H.parent[n]
            for n in reversed(path):
                p, a = H.parent[n], H.sym[n]
                v, at = self.st[p], self._at[p]
                new = list(v)
                for b in range(self.B - 1, -1, -1):
                    gb = self._guard(self.g[a][b], at)
                    tsel = self.t[a][b]
                    term = None
                    for k in range(len(self.T) - 1, -1, -1):
                        tm = self.T[k][0]
                        x = v[tm[0]] if len(tm) == 1 else z3.If(v[tm[0]] < v[tm[1]], v[tm[0]], v[tm[1]])
                        term = x if term is None else z3.If(tsel == k, x, term)
                    for i in range(self.K):
                        x = v[i]
                        cand = (x, x + 1, x - 1, z3.BitVecVal(0, W), x + 2, x - 2, z3.BitVecVal(1, W), x >> 1, x << 1,
                                x + term, x - term, term, z3.BitVecVal(2, W), x + 3, x - 3)
                        r = cand[0]
                        for k in range(len(OPS) - 1, 0, -1):
                            r = z3.If(self.o[a][b][i] == k, cand[k], r)
                        new[i] = z3.If(gb, r, new[i])
                self.st[n] = new
                self._shown(n)

    def depth(self, n):
        d = 0
        while n:
            n, d = self.H.parent[n], d + 1
        return d

    def solve(self, ceiling, seconds):
        self.s.set("timeout", max(1, int(seconds * 1000)))
        r = self.s.check(z3.ULE(self.price, ceiling))
        if r == z3.sat:
            return self.read(self.s.model())
        return "none" if r == z3.unsat else None

    def read(self, M):
        ev = lambda x: M.eval(x, model_completion=True).as_long()
        sgn = lambda x: x - (1 << W) if x >= 1 << (W - 1) else x
        init = [sgn(ev(x)) for x in self.init]
        blocks = []
        for a in range(len(self.H.syms)):
            rows = []
            for b in range(self.B):
                g = [(ev(sel) - 1, z3.is_true(M.eval(neg, model_completion=True))) for sel, neg in self.g[a][b] if ev(sel)]
                rows.append((g, ev(self.t[a][b]), [ev(o) for o in self.o[a][b]]))
            blocks.append(rows)
        disp = []
        for d in range(self.D):
            g = [(ev(sel) - 1, z3.is_true(M.eval(neg, model_completion=True))) for sel, neg in self.dg[d] if ev(sel)]
            disp.append((g, ev(self.dt[d])))
        coef = [[[1 if z3.is_true(M.eval(self.cp[t][s][i], model_completion=True)) else
                  -1 if z3.is_true(M.eval(self.cn[t][s][i], model_completion=True)) else 0 for i in range(self.K)]
                 for s in range(len(self.cp[t]))] for t in range(len(self.tmpls))]
        price = ev(self.price)
        p = Prog(self.H.syms, self.K, init, blocks, disp, self.tmpls, coef, price, self.A, self.T)
        p.sk = self
        p.vals = [ev(x) if z3.is_bv(x) else z3.is_true(M.eval(x, model_completion=True)) for x in selectors(self)]
        return p


def wrong(m, H):
    """The beginnings heard that m answers wrongly."""
    st = [None] * len(H.parent)
    st[0] = m.init
    bad = [0] if m.show(m.init) != H.shown[0] else []
    for n in range(1, len(H.parent)):
        st[n] = m.step(st[H.parent[n]], H.sym[n])
        if m.show(st[n]) != H.shown[n]:
            bad.append(n)
    return bad


KS = (1, 2, 3, 4)  # numbers a program keeps, at most
B, D = 3, 6  # branches a symbol has at most, and the display
CEIL = 60  # the first ceiling of the price
PER = 20  # seconds a shape is given at a time (twice as long every time it runs out, up to 8 PER)
NEED = 14  # sure after so many checks in a row answered rightly (as guarded.py)
SLACK = 6  # a rival costs at most so much more than the program kept


def selectors(sk):
    """Every choice the solver makes for a shape (for a rival: not all of them as in the program kept)."""
    out = list(sk.init)
    for a in range(len(sk.H.syms)):
        for b in range(sk.B):
            out += [x for g in sk.g[a][b] for x in g] + [sk.t[a][b]] + list(sk.o[a][b])
    out += [x for g in sk.dg for y in g for x in y] + list(sk.dt)
    out += [x for t in sk.cp for s in t for x in s] + [x for t in sk.cn for s in t for x in s]
    return out


def ready(H, log=lambda *a: None):
    """The kept formulas of every shape (made anew when a new form of answer is heard)."""
    tmpls = sorted({form(y)[0] for y in H.shown})
    if getattr(H, "ptmpls", None) != tmpls:
        H.ptmpls, H.psk, H.plow, H.pslow = tmpls, {}, {}, {}
        H.pactive = getattr(H, "pactive", set())
    return tmpls


def depths(H):
    dep = [0] * len(H.parent)
    for n in range(1, len(H.parent)):
        dep[n] = dep[H.parent[n]] + 1
    return dep


def sketch(H, K, dep, short=SHORT):
    sk = H.psk.get(K)
    if sk is None:
        sk = H.psk[K] = Sketch(H, K, B, D, H.ptmpls)
    sk.add([n for n in range(len(H.parent)) if dep[n] <= short] + sorted(H.pactive))
    return sk


def explain(H, deadline, log=lambda *a: None, short=SHORT):
    """The cheapest program found, over the shapes, that answers everything heard (None when time runs out first). Of
    a program that answers something heard wrongly, the beginnings up to its first wrong answers go into the formulas
    of every shape (H.pactive). A shape shown to have nothing under a price keeps that bound."""
    ready(H, log)
    dep = depths(H)
    best, later, t0 = None, set(), time.time()
    while time.time() < deadline:
        bound = lambda K: H.plow.get(K, KEEP * K)
        left = [K for K in KS if K not in later and (best is None or bound(K) < best.total)]
        if not left:
            if best is None and later:
                later = set()
                continue
            break
        K = min(left, key=lambda K: (bound(K), K))
        sk = sketch(H, K, dep, short)
        ceiling = best.total - 1 if best is not None else max(CEIL, bound(K) + 20)
        m = sk.solve(ceiling, min(PER * 2 ** min(H.pslow.get(K, 0), 3), deadline - time.time()))
        if m is None:
            H.pslow[K] = H.pslow.get(K, 0) + 1
            later.add(K)
            log(f"    K={K}: out of time under {ceiling} ({time.time() - t0:.0f} s)")
            continue
        if m == "none":
            H.plow[K] = max(bound(K), ceiling + 1)
            log(f"    K={K}: nothing under {ceiling} ({time.time() - t0:.0f} s)")
            continue
        bad = wrong(m, H)
        log(f"    K={K}: price {m.total}, {len(sk.st)} beginnings, {len(bad)} wrong ({time.time() - t0:.0f} s)")
        if bad:
            for n in sorted(bad, key=lambda n: dep[n])[:10]:
                H.pactive.add(n)
            continue
        if best is None or m.total < best.total:
            best = m
            best.key = K
    return best


def rival(m, H, deadline, log=lambda *a: None, tries=4):
    """A program that answers everything heard, costs at most SLACK more than m and parts from it after some story of
    at most 10 symbols: (the program, the story), or None."""
    import guarded
    sk = H.psk.get(getattr(m, "key", None))
    if sk is None or sk is not getattr(m, "sk", None):  # (the formulas m was read from were made anew)
        return None
    sel = selectors(sk)
    M = [z3.simplify(x == z3.BitVecVal(v, x.size()) if z3.is_bv(x) else (x if v else z3.Not(x)))
         for x, v in zip(sel, m.vals)] if hasattr(m, "vals") else None
    if M is None:
        return None
    lits = []
    for _ in range(tries):
        if time.time() > deadline:
            return None
        q = z3.Bool(f"r{len(getattr(sk, 'rlits', []))}")
        sk.rlits = getattr(sk, "rlits", []) + [q]
        sk.s.add(z3.Implies(q, z3.Not(z3.And(M))))
        lits.append(q)
        while True:
            sk.s.set("timeout", max(1, int(min(30, deadline - time.time()) * 1000)))
            r = sk.s.check(z3.ULE(sk.price, m.total + SLACK), *lits)
            if r != z3.sat:
                return None
            o = sk.read(sk.s.model())
            bad = wrong(o, H)
            if not bad:
                break
            dep = depths(H)
            for n in sorted(bad, key=lambda n: dep[n])[:10]:
                H.pactive.add(n)
            sk.add(sorted(H.pactive))
        w = guarded.parting(m, o)
        if w is not None:
            return o, w
        M = [z3.simplify(x == z3.BitVecVal(v, x.size()) if z3.is_bv(x) else (x if v else z3.Not(x)))
             for x, v in zip(sel, o.vals)]
    return None


def learn(syms, oracle, data, rng, asks=40, deadline=None, H=None, log=lambda *a: None, cap=0, short=SHORT):
    """As guarded.learn: the stories taught on (and H, if given), then up to asks questions: a story that parts the
    program kept from a rival, else long stories as a check; where the program is wrong it is looked for again. Sure
    when NEED checks in a row were answered rightly. With cap, it stops when the program costs more."""
    import parts
    deadline = deadline or time.time() + 600
    if H is None:
        H = parts.Heard(syms, oracle([]))
        for w, _ in data:
            H.add(list(w), [oracle(list(w[:i])) for i in range(1, len(w) + 1)])
    m = explain(H, deadline, log, short=short)
    asked, row = 0, 0
    log(f"  kept {m}")
    while m is not None and asked < asks and row < NEED and time.time() < deadline and not (cap and m.total > cap):
        kind, w = "a check", None
        rv = rival(m, H, min(deadline, time.time() + 60), log) if row < 4 else None
        if rv is not None:
            kind = "a rival"
            w = rv[1] + parts.story(syms, rng, max(0, 24 - len(rv[1])))
        if w is None:
            kind = ("plain", "again", "plain", "again", "alive", "pumped")[row % 6] if row >= 4 else ("plain", "again")[row % 2]
            w = parts.alive(m, syms, rng, rng.randint(*parts.LONG)) if kind == "alive" else \
                parts.pumped(H, rng, parts.LONG[1]) if kind == "pumped" else None
            if w is None:
                w = parts.story(syms, rng, rng.randint(*parts.LONG), 0.3 if kind == "again" else 0.0)
        asked += 1
        H.add(w, [oracle(w[:i]) for i in range(1, len(w) + 1)])
        if all(m.run(w[:i]) == H.shown[H.index[tuple(w[:i])]] for i in range(1, len(w) + 1)):
            row += kind != "a rival"
            log(f"  asked {asked} ({kind}): answered rightly")
            continue
        row = 0
        m = explain(H, deadline, log, short=short)
        log(f"  asked {asked} ({kind}): answered wrongly; kept {m}")
    if m is not None:
        m.sure = row >= NEED
    return m, asked, H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("family")
    ap.add_argument("--minutes", type=float, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ask", type=int, default=0, help="questions asked (0: only what was heard is explained)")
    ap.add_argument("--long", type=int, default=10, help="random stories of 60-120 symbols heard besides the 300 short ones")
    a = ap.parse_args()
    spec = importlib.util.spec_from_file_location("fam", a.family)
    fam = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fam)
    syms = list(fam.ALPHABET)
    oracle = lambda w: str(fam.answer(list(w)))
    import parts
    rng = random.Random(a.seed)
    H = parts.Heard(syms, oracle([]))
    for _ in range(300):
        w = [rng.choice(syms) for _ in range(rng.randint(1, 4))]
        H.add(w, [oracle(w[:i]) for i in range(1, len(w) + 1)])
    for _ in range(a.long):
        w = [rng.choice(syms) for _ in range(rng.randint(60, 120))]
        H.add(w, [oracle(w[:i]) for i in range(1, len(w) + 1)])
    t0 = time.time()
    if a.ask:
        m = learn(syms, oracle, [], rng, asks=a.ask, deadline=t0 + a.minutes * 60, H=H, log=lambda *x: print(*x, flush=True))[0]
    else:
        m = explain(H, t0 + a.minutes * 60, log=lambda *x: print(*x, flush=True))
    print(m, f"({time.time() - t0:.0f} s)", "sure" if m is not None and m.sure else "")
    if m is not None:
        for L in (20, 100, 500):
            tr = random.Random(1000 + L)
            seqs = [[tr.choice(syms) for _ in range(L)] for _ in range(300)]
            print(L, 100 * sum(m.run(s) == oracle(s) for s in seqs) / 300)


if __name__ == "__main__":
    main()
