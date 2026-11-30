"""A rule as a short program over a few whole numbers, found by a solver (stage 103).

lists.py says a machine as guarded commands, and its formulas hold a number as one variable for every value it may
take at every beginning (order encoding): a beginning of a hundred symbols makes the formulas a hundred times bigger,
and every new kind of step (half of it, the smaller of two, add what another holds) is a new table of values to write
out. The rules the authors write are short programs in Python over a few whole numbers: 'if bathers > 0: bathers -= 1',
'steam //= 2', 'score += multiplier', 'sold += min(rugs, buyers)'. Here a rule is looked for as such a program:

  - a few whole numbers (K at most 4), each starting at 0..3;
  - every symbol has a list of at most B branches, tried in order: the first whose guard holds is done, and when none
    holds nothing changes. A guard reads at most two tests (each may be negated): a number against 0..3, or two numbers
    against each other. A branch may name one term (a number, or the smaller of two), and moves every number by one
    line of whole arithmetic: keep it, add or take 1, 2 or 3, set it to 0, 1 or 2, halve it (rounded down), double it,
    add or take the term, or set it to the term. All of a branch reads the numbers as they were before the symbol;
  - what is shown is a list of guards too, each giving words with places for numbers; a place is filled by one number,
    or minus it, or the sum of two numbers each taken with its sign.

Every part is paid for (a number kept 3, a test 2 or 3, a branch that moves something 1, a move 1 to 3, a term 1 or 3,
a start above 0 2) and the cheapest program that answers everything heard is looked for (minimum description length).

The formulas are clauses for CaDiCaL (Biere et al. 2024). Every choice is one of a few true/false variables, exactly
one of which holds; a number at a beginning is written in binary, as wide as a beginning of that length needs (a
program whose numbers would not fit is not looked for), so every step is a small circuit and a beginning of any length
costs about the same. The price is a sum of the choices made, counted by a totalizer (Bailleux and Boufkhad 2003) whose
outputs say 'the price is above k': a ceiling is one assumption, and nothing is written again when it falls. (The same
program over bit-vectors in z3, the price an adder of twelve bits, took 15-80 s a solve on 5-18 beginnings of the
bathhouse under its own price.) The solver is given the short beginnings first and, of a program found that answers
something heard wrongly, the beginnings up to its first wrong answers (as guarded.py). The solver of a shape is kept
with all it learnt from one ceiling to the next (glucose, stopped from outside at a deadline).

    python progs.py FAMILY/family.py [--minutes 10] [--ask 0] [--long 10]
"""
import argparse, importlib.util, itertools, random, re, threading, time
import numpy as np
from array import array
from pysat.card import ITotalizer
from pysat.solvers import Solver

SLOT = re.compile(r"-?\d+")
NAMES = "abcd"
OPS = ("keep", "+1", "-1", "=0", "+2", "-2", "=1", "//2", "*2", "+t", "-t", "=t", "=2", "+3", "-3")
OPCOST = (0, 1, 1, 1, 2, 2, 2, 2, 2, 1, 1, 1, 2, 3, 3)  # (a move with the term also pays for the term)
WITH_T = (9, 10, 11)
KEEP = 3  # the price of a number kept
START = 2  # of a number that starts above 0
BRANCH = 1  # of a branch that moves something, and of every branch of the display that reads a test
SHORT = 2  # beginnings of at most so many symbols are in the formulas from the start
SEE = 3  # tests the display reads at most
ENGINE = "glucose4"  # (stopped from outside at the deadline, so one solver of a shape is kept all along)
TOP = 100  # the largest ceiling the totalizer can say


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


def combos(K):
    """What fills a place for a number: nothing (0), a number or minus it, or two numbers each with its sign."""
    out = [()]
    for i in range(K):
        out += [((i, 1),), ((i, -1),)]
    for i, j in itertools.combinations(range(K), 2):
        out += [((i, si), (j, sj)) for si in (1, -1) for sj in (1, -1)]
    return out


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
                p += T[self.T[term]] if any(o in WITH_T for o in ops) else 0
        p += sum(A[self.A[k]] + BRANCH for k in self.disp[1])
        return p + sum(bool(c) for t in self.coef for cs in t for c in cs)

    def show(self, v):
        _, tests, cells = self.disp
        t = cells[sum(1 << j for j, k in enumerate(tests) if test(self.A[k], v))]
        y = self.tmpls[t]
        if "\0" not in y:
            return y
        vals = [str(sum(c * x for c, x in zip(cs, v))) for cs in self.coef[t]]
        p = y.split("\0")
        return "".join(x + z for x, z in zip(p, vals + [""]))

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
                if not g:
                    break
            while rows and rows[-1][1] == "nothing":
                rows.pop()
            if not rows:
                words.append(f"{s}: nothing")
            else:
                words.append(f"{s}: " + "; else ".join((f"if {c}: {m}" if c else m) for c, m in rows))
        sh = []
        _, tests, cells = self.disp
        for c, t in enumerate(cells):
            y = self.tmpls[t]
            if "\0" in y:
                vals = ["{" + ("+".join(("-" if c < 0 else "") + NAMES[i] for i, c in enumerate(cs) if c).replace("+-", "-")
                               or "0") + "}" for cs in self.coef[t]]
                p = y.split("\0")
                y = "".join(x + z for x, z in zip(p, vals + [""]))
            cond = " and ".join(say_test(self.A[k], not c >> j & 1) for j, k in enumerate(tests))
            sh.append(f"if {cond}: {y!r}" if cond else repr(y))
        st = ", ".join(f"{NAMES[i]}={x}" for i, x in enumerate(self.init) if x)
        return (f"a program of {self.K} number{'s' * (self.K > 1)} (price {self.total}): " + " | ".join(words) +
                " | shown: " + "; else ".join(sh) + (f" | start {st}" if st else ""))


def width(d):
    """Bits of a number at a beginning of d symbols (two's complement; the two highest bits must agree, so a number
    stays within a quarter of what the bits hold and one line of arithmetic on it cannot overflow)."""
    return (3 * d + 4).bit_length() + 3


class Circ:
    """Clauses, and gates folded where an input is a constant (the literal 1 is true)."""

    def __init__(self):
        self.top, self.T = 1, 1
        self.cl = [[1]]

    def var(self):
        self.top += 1
        return self.top

    def add(self, c):
        out = []
        for x in c:
            if x == self.T:
                return
            if x != -self.T:
                out.append(x)
        self.cl.append(out)

    def one(self, xs):
        """Exactly one of xs (a ladder for many)."""
        self.add(list(xs))
        if len(xs) <= 6:
            for x, y in itertools.combinations(xs, 2):
                self.add([-x, -y])
            return
        prev = None
        for x in xs:
            s = self.var()
            self.add([-x, s])
            if prev is not None:
                self.add([-prev, s])
                self.add([-x, -prev])
            prev = s

    def AND(self, xs):
        T, out = self.T, []
        for x in xs:
            if x == -T:
                return -T
            if x != T and x not in out:
                out.append(x)
        if any(-x in out for x in out):
            return -T
        if not out:
            return T
        if len(out) == 1:
            return out[0]
        v = self.var()
        for x in out:
            self.cl.append([-v, x])
        self.cl.append([v] + [-x for x in out])
        return v

    def OR(self, xs):
        return -self.AND([-x for x in xs])

    def XOR(self, a, b):
        T = self.T
        if a in (T, -T):
            return -b if a == T else b
        if b in (T, -T):
            return -a if b == T else a
        if a == b:
            return -T
        if a == -b:
            return T
        v = self.var()
        self.cl += [[-v, a, b], [-v, -a, -b], [v, -a, b], [v, a, -b]]
        return v

    def ITE(self, c, x, y):
        T = self.T
        if c == T or x == y:
            return x
        if c == -T:
            return y
        v = self.var()
        self.add([-c, -x, v])
        self.add([-c, x, -v])
        self.add([c, -y, v])
        self.add([c, y, -v])
        return v

    def MAJ(self, a, b, c):
        T = self.T
        for x, y, z in ((a, b, c), (b, a, c), (c, a, b)):
            if x == T:
                return self.OR([y, z])
            if x == -T:
                return self.AND([y, z])
        v = self.var()
        self.cl += [[-a, -b, v], [-a, -c, v], [-b, -c, v], [a, b, -v], [a, c, -v], [b, c, -v]]
        return v

    def const(self, c, w):
        return [self.T if (c >> j) & 1 else -self.T for j in range(w)]

    def plus(self, X, Y, cin=None):
        c = -self.T if cin is None else cin
        out = []
        for x, y in zip(X, Y):
            out.append(self.XOR(self.XOR(x, y), c))
            c = self.MAJ(x, y, c)
        return out

    def minus(self, X, Y):
        return self.plus(X, [-y for y in Y], self.T)

    def eq(self, X, Y):
        return self.AND([-self.XOR(x, y) for x, y in zip(X, Y)])

    def lt(self, X, Y):  # (signed; the difference cannot overflow, so its sign says it)
        return self.minus(X, Y)[-1]


def ext(X, w):
    return list(X) + [X[-1]] * (w - len(X))


class Space:
    """The formulas of one shape (K numbers, B branches a symbol, D branches of the display), kept and grown."""

    def __init__(self, H, K, tmpls, B=3, D=6):
        self.H, self.K, self.B, self.D, self.tmpls = H, K, B, D, tmpls
        self.A, self.T, self.C = atoms(K), terms(K), combos(K)
        self.ai = {x: k for k, (x, _) in enumerate(self.A)}
        nA, nT, S = len(self.A), len(self.T), len(H.syms)
        f = self.f = Circ()
        self.costs = []
        acost = [0] + [c for _, c in self.A for _ in (0, 1)]  # (none, then every test and its negation)
        tcost = [c for _, c in self.T]

        def group(n, weights=None):
            xs = [f.var() for _ in range(n)]
            f.one(xs)
            if weights:
                for c in range(1, max(weights) + 1):
                    u = f.var()
                    self.costs.append(u)
                    for x, w in zip(xs, weights):
                        if w >= c:
                            f.add([-x, u])
            return xs

        def pay(lit, w):
            for _ in range(w):
                u = f.var()
                self.costs.append(u)
                f.add([-lit, u])

        def ordered(g1, g2):  # (the second test only when the first is there, and of a later index)
            f.add([-g1[0], g2[0]])
            q = None
            for k in range(1, len(g1)):
                f.add([-g2[k]] + ([q] if q is not None else []))
                q2 = f.var()
                f.add([-g1[k], q2])
                if q is not None:
                    f.add([-q, q2])
                f.add([-q2, g1[k]] + ([q] if q is not None else []))
                q = q2

        self.I = [group(4, [0, START, START, START]) for _ in range(K)]
        self.G = [[[group(2 * nA + 1, acost) for _ in range(2)] for _ in range(self.B)] for _ in range(S)]
        self.TT = [[group(nT) for _ in range(self.B)] for _ in range(S)]
        self.O = [[[group(len(OPS), list(OPCOST)) for _ in range(K)] for _ in range(self.B)] for _ in range(S)]
        for a in range(S):
            for b in range(self.B):
                ordered(*self.G[a][b])
                any_t = f.OR([o[k] for o in self.O[a][b] for k in WITH_T])
                for k in range(nT):
                    for c in range(tcost[k]):
                        u = f.var()
                        self.costs.append(u)
                        f.add([-self.TT[a][b][k], -any_t, u])
                f.add([any_t, self.TT[a][b][0]])
                pay(f.OR([o[k] for o in self.O[a][b] for k in range(1, len(OPS))]), BRANCH)
                if b:  # (after a branch that holds always nothing is done: those after it are left as they are)
                    q = self.G[a][b - 1][0][0]
                    f.add([-q, self.G[a][b][0][0]])
                    for o in self.O[a][b]:
                        f.add([-q, o[0]])
        # what is shown: a table over at most SEE tests (as guarded.py): the tests in the order of their index, and
        # the words of every row of the table (a row of a test not read is not looked at)
        self.TG = [group(nA + 1, [0] + [c for _, c in self.A]) for _ in range(SEE)]
        for t in range(SEE):
            pay(-self.TG[t][0], BRANCH)
            if t:
                ordered(self.TG[t - 1], self.TG[t])
        self.TB = [group(len(tmpls)) for _ in range(2 ** SEE)]
        for t in range(SEE):
            for c in range(2 ** SEE):
                if c >> t & 1:
                    f.add([-self.TG[t][0], self.TB[c][0]])
        nslots = [y.count("\0") for y in tmpls]
        self.CO = [[group(len(self.C), [len(c) for c in self.C]) for _ in range(nslots[t])] for t in range(len(tmpls))]
        # numbers kept: one that nothing moves and that starts at 0 is not paid for; kept ones come first
        self.used = []
        for i in range(K):
            u = f.var()
            f.add([self.I[i][0], u])
            for a in range(S):
                for b in range(self.B):
                    for k in range(1, len(OPS)):
                        f.add([-self.O[a][b][i][k], u])
            pay(u, KEEP)
            self.used.append(u)
        for i in range(1, K):
            f.add([-self.used[i], self.used[i - 1]])
        # (and the numbers moved come in the order of the first branch that moves them: the same program with its
        # numbers named otherwise is not looked at again)
        first = []
        for i in range(K):
            m, row = -f.T, []
            for a in range(S):
                for b in range(self.B):
                    m = f.OR([m, -self.O[a][b][i][0]])
                    row.append(m)
            first.append(row)
        # (with the hint 'the number shown is a', a comes first and the others are in that order among themselves)
        self.sym_all, self.sym_rest = f.var(), f.var()
        for i in range(1, K):
            for x, y in zip(first[i], first[i - 1]):
                f.add([-self.sym_all, -x, y])
                if i >= 2:
                    f.add([-self.sym_rest, -x, y])
        self.hint = [self.CO[0][0][self.C.index(((0, 1),))]] if tmpls == ["\0"] else None
        tot = ITotalizer(lits=self.costs, ubound=TOP, top_id=f.top)
        f.top = tot.top_id
        f.cl += tot.cnf.clauses
        self.rhs = list(tot.rhs)
        tot.delete()
        self.sel = sorted({x for g in self.selector_groups() for x in g})
        self.X, self.at = {}, {}
        w0 = width(0)
        self.X[0] = [[f.OR([self.I[i][1], self.I[i][3]]), f.OR([self.I[i][2], self.I[i][3]])] + [-f.T] * (w0 - 2)
                     for i in range(K)]
        self.at[0] = self._atoms(self.X[0])
        self._shown(0)
        self.s = Solver(name=ENGINE, bootstrap_with=f.cl)
        self.size = len(f.cl)
        f.cl = []
        self.lean([0], moves=True)

    def lean(self, nodes, moves=False):
        """Stage 104: what the intuition imagines (H.sketch, intuit.py), given to the solver as the side it tries first
        of every choice it makes (its phases), never as a constraint: the numbers it sees behind the beginnings, and
        for every symbol the likeliest move on every number in the first branch."""
        sk = getattr(self.H, "sketch", None)
        if not sk:
            return
        lits, T = [], self.f.T
        tr = sk.get("trace") or {}
        for n in nodes:
            for i, v in (tr.get(n) or {}).items():
                if i < self.K and n in self.X:
                    X = self.X[n][i]
                    for j, x in enumerate(X):
                        if x not in (T, -T):
                            lits.append(x if (v >> j) & 1 else -x)
        if moves:
            p = sk["ops"]
            for a in range(min(len(self.H.syms), p.shape[0])):
                for i in range(min(self.K, p.shape[1])):
                    keep = np.prod(1 - p[a, i, 1:])
                    k = 0 if keep >= p[a, i, 1:].max() else int(p[a, i, 1:].argmax()) + 1
                    lits.append(self.O[a][0][i][k])
        if lits:
            self.s.set_phases(lits)

    def selector_groups(self):
        out = list(self.I)
        for a in range(len(self.H.syms)):
            for b in range(self.B):
                out += self.G[a][b] + [self.TT[a][b]] + self.O[a][b]
        out += self.TG + self.TB
        for t in self.CO:
            out += t
        return out

    def _atoms(self, X):
        f, out = self.f, []
        for (k, i, j), _ in self.A:
            x = X[i]
            sgn, mag = x[-1], x[:-1]
            if k == "=":
                out.append(f.AND([-b for b in x]))
            elif k == ">":
                out.append(f.AND([-sgn, f.OR(mag)]))
            elif k == "<":
                out.append(sgn)
            elif k == ">=" and j == 2:
                out.append(f.AND([-sgn, f.OR(mag[1:])]))
            elif k == ">=" and j == 3:
                out.append(f.AND([-sgn, f.OR(mag[2:] + [f.AND(mag[:2])])]))
            elif k == "<r":
                out.append(f.lt(x, X[j]))
            elif k == "=r":
                out.append(f.eq(x, X[j]))
            else:
                out.append(f.lt(X[j], x))
        return out

    def _test(self, g, at):
        """The literal of what the test chosen by group g says over the atoms at."""
        f = self.f
        t = f.var()
        f.add([-g[0], t])
        for k, x in enumerate(at):
            for neg in (0, 1):
                sel, lit = g[1 + 2 * k + neg], (-x if neg else x)
                f.add([-sel, -lit, t])
                f.add([-sel, lit, -t])
        return t

    def _fire(self, guards):
        """For guards tried in order: the literal of each being the first that holds, and of none holding."""
        f, out, before = self.f, [], self.f.T
        for g in guards:
            out.append(f.AND([before, g]))
            before = f.AND([before, -g])
        return out, before

    def _shown(self, n):
        f = self.f
        X, at = self.X[n], self.at[n]
        tmpl, nums = form(self.H.shown[n])
        if tmpl not in self.tmpls:
            f.add([])
            return
        t = self.tmpls.index(tmpl)
        lits = []
        for g in self.TG:
            u = f.var()
            f.add([-g[0], -u])
            for k, x in enumerate(at):
                f.add([-g[k + 1], -x, u])
                f.add([-g[k + 1], x, -u])
            lits.append(u)
        for c in range(2 ** SEE):
            f.add([-f.AND([lits[j] if c >> j & 1 else -lits[j] for j in range(SEE)]), self.TB[c][t]])
        for s, x in enumerate(nums):
            w = max(len(X[0]), abs(x).bit_length() + 3)
            V = [ext(v, w) for v in X]
            neg, rest = {}, {}
            for ci, c in enumerate(self.C):
                sel = self.CO[t][s][ci]
                if not c:
                    if x != 0:
                        f.add([-sel])
                    continue
                if len(c) == 1:
                    i, si = c[0]
                    lhs, rhs = V[i], f.const(si * x, w)
                else:
                    (i, si), (j, sj) = c
                    if (i, si) not in rest:  # (x minus what the first number gives)
                        rest[i, si] = f.minus(f.const(x, w), V[i]) if si > 0 else f.plus(f.const(x, w), V[i])
                    if sj < 0 and j not in neg:
                        neg[j] = f.minus(f.const(0, w), V[j])
                    lhs, rhs = (V[j] if sj > 0 else neg[j]), rest[i, si]
                for p, q in zip(lhs, rhs):
                    f.add([-sel, -p, q])
                    f.add([-sel, p, -q])

    def add(self, nodes):
        """The beginnings of nodes (each with all before it) put in the formulas."""
        H, f = self.H, self.f
        new = []
        for n in nodes:
            path = []
            while n not in self.X:
                path.append(n)
                n = H.parent[n]
            new += path
        for n in sorted(set(new), key=self.depth):
            p, a = H.parent[n], H.sym[n]
            w = width(self.depth(n))
            V, at = [ext(v, w) for v in self.X[p]], self.at[p]
            fires, none = self._fire([f.AND([self._test(g, at) for g in self.G[a][b]]) for b in range(self.B)])
            cands = []  # (what a branch may name)
            for tm, _ in self.T:
                if len(tm) == 1:
                    cands.append(V[tm[0]])
                else:
                    i, j = tm
                    lt = at[self.ai["<r", i, j]]
                    cands.append([f.ITE(lt, x, y) for x, y in zip(V[i], V[j])])
            terms_b = []
            for b in range(self.B):
                if len(cands) == 1:
                    terms_b.append(cands[0])
                    continue
                tb = [f.var() for _ in range(w)]
                for k, c in enumerate(cands):
                    sel = self.TT[a][b][k]
                    for x, y in zip(c, tb):
                        f.add([-sel, -x, y])
                        f.add([-sel, x, -y])
                terms_b.append(tb)
            out = []
            for i in range(self.K):
                x = V[i]
                c = lambda k: f.plus(x, f.const(k, w))
                common = {0: x, 1: c(1), 2: c(-1), 3: f.const(0, w), 4: c(2), 5: c(-2), 6: f.const(1, w),
                          7: x[1:] + [x[-1]], 8: [-f.T] + x[:-1], 12: f.const(2, w), 13: c(3), 14: c(-3)}
                y = [f.var() for _ in range(w)]
                for b in range(self.B):
                    tb = terms_b[b]
                    cand = dict(common)
                    cand[9], cand[10], cand[11] = f.plus(x, tb), f.minus(x, tb), tb
                    for k in range(len(OPS)):
                        sel = self.O[a][b][i][k]
                        for p, q in zip(cand[k], y):
                            f.add([-fires[b], -sel, -p, q])
                            f.add([-fires[b], -sel, p, -q])
                for p, q in zip(x, y):
                    f.add([-none, -p, q])
                    f.add([-none, p, -q])
                f.add([-y[-1], y[-2]])
                f.add([y[-1], -y[-2]])
                out.append(y)
            self.X[n] = out
            self.at[n] = self._atoms(out)
            self._shown(n)
        for c in f.cl:
            self.s.add_clause(c)
        self.size += len(f.cl)
        f.cl = []
        self.lean(new)

    def depth(self, n):
        d = 0
        while n:
            n, d = self.H.parent[n], d + 1
        return d

    def mode(self, hint):
        """The assumptions of a mode: the numbers in their order, or the hint and the others in theirs."""
        return [self.sym_rest] + self.hint if hint else [self.sym_all]

    def check(self, assume, deadline):
        """True, False, or None when the deadline comes first (the solver is stopped from outside)."""
        left = deadline - time.time()
        if left <= 0:
            return None
        t = threading.Timer(left, self.s.interrupt)
        t.start()
        try:
            r = self.s.solve_limited(assumptions=assume, expect_interrupt=True)
        finally:
            t.cancel()
            self.s.clear_interrupt()
        return r

    def solve(self, ceiling, deadline, extra=()):
        """A program under the ceiling, "none" when there is none, or None when time runs out first."""
        r = self.check(([-self.rhs[ceiling]] if ceiling < len(self.rhs) else []) + list(extra), deadline)
        if r is None:
            return None
        if r is False:
            return "none"
        m = self.s.get_model()
        return self.read({x: m[x - 1] > 0 for x in self.sel})

    def read(self, val):
        pick = lambda g: next(k for k, x in enumerate(g) if val.get(x))
        init = [pick(g) for g in self.I]
        guard = lambda grps: [((k - 1) // 2, bool((k - 1) % 2)) for k in map(pick, grps) if k]
        blocks = [[(guard(self.G[a][b]), pick(self.TT[a][b]), [pick(o) for o in self.O[a][b]]) for b in range(self.B)]
                  for a in range(len(self.H.syms))]
        tests = [pick(g) - 1 for g in self.TG if pick(g)]
        disp = ("table", tests, [pick(self.TB[c]) for c in range(2 ** len(tests))])
        coef = []
        for t in range(len(self.tmpls)):
            cs = []
            for grp in self.CO[t]:
                c = [0] * self.K
                for i, si in self.C[pick(grp)]:
                    c[i] = si
                cs.append(c)
            coef.append(cs)
        p = Prog(self.H.syms, self.K, init, blocks, disp, self.tmpls, coef, 0, self.A, self.T)
        p.total = p.cost = p.price()
        p.sk = self
        p.vals = [x for x in self.sel if val.get(x)]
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
STEP = 4  # the ceiling of the price rises by so much when there is nothing under it
PEN, HINT, LATE = 4, 10, 2  # (see key)
GUIDE = 6  # a shape within the sketch of the intuition goes so much ahead (stage 104)
DESCEND = False  # within the sketch the ceiling starts at the top and falls (stage 105: a person takes the first rule
# that fits the structure seen and then makes it simpler, and does not prove first that no simpler rule exists; off:
# with the true sketch it found none of the seven held-out dream programs the search missed, see README stage 105)
TOUCH, MOVE = 0.1, 0.0  # a symbol is taken to leave a number below this chance of moving it; a move below this is ruled
# out (none: on the CPU-taught network a rare move, halving, fell below 0.04 where it was needed)
PER = 30  # seconds a shape is given at a time (twice as long every time it runs out, up to 8 PER)
NEED = 14  # sure after so many checks in a row answered rightly (as guarded.py)
SLACK = 6  # a rival costs at most so much more than the program kept
LAST = 3  # rivals asked about at most once the checks are passed (stage 65: sure only on the final data)


def ready(H, log=lambda *a: None):
    """The kept formulas of every shape (made anew when a new form of answer is heard)."""
    tmpls = sorted({form(y)[0] for y in H.shown})
    if getattr(H, "ptmpls", None) != tmpls:
        H.ptmpls, H.psk, H.plow, H.pslow = tmpls, {}, {}, {}
        H.pactive = getattr(H, "pactive", {})  # (shape -> the beginnings that showed its programs wrong)
    return tmpls


def depths(H):
    dep = [0] * len(H.parent)
    for n in range(1, len(H.parent)):
        dep[n] = dep[H.parent[n]] + 1
    return dep


def space(H, sh, dep, short=SHORT):
    """The formulas of a shape (K numbers, with the hint or not: each has its own solver and its own beginnings)."""
    sk = H.psk.get(sh)
    if sk is None:
        sk = H.psk[sh] = Space(H, sh[0], H.ptmpls)
    sk.add([n for n in range(len(H.parent)) if dep[n] <= short] + sorted(H.pactive.get(sh, ())))
    return sk


def shapes(H):
    """The shapes searched: K numbers, and for a rule that shows one number, also with the hint 'it is a'."""
    hint = H.ptmpls == ["\0"]  # (with the hint, four numbers are looked for only with it: the slowest shape)
    out = [(K, h) for K in KS for h in ((True, False) if hint else (False,)) if not (hint and K == KS[-1] and not h)]
    sk = getattr(H, "sketch", None)  # (stage 104: the sketch said by the intuition, intuit.py: a shape of its own)
    if sk is not None:
        out = [(K, hint, True) for K in sk["K"]] + out
    return out


def guide(H, sh, sk):
    """The assumptions of a shape searched within the sketch: a symbol does not move a number the sketch says it
    leaves (in any branch), nor by a move the sketch finds unlikely."""
    if len(sh) < 3:
        return []
    p, out = H.sketch["ops"], []
    for a in range(len(H.syms)):
        for i in range(sk.K):
            touch = 1 - np.prod(1 - p[a, i, 1:]) if a < p.shape[0] and i < p.shape[1] else 0.0
            for b in range(sk.B):
                if touch < TOUCH:
                    out.append(sk.O[a][b][i][0])
                else:
                    out += [-sk.O[a][b][i][k] for k in range(1, len(OPS)) if p[a, i, k] < MOVE]
    fix = H.sketch.get("fix") or {}  # (stage 105: values of the numbers behind beginnings taken as known)
    for n, vals in fix.items():
        if n in sk.X:
            for i, v in vals.items():
                if i < sk.K:
                    out += [x if (v >> j) & 1 else -x for j, x in enumerate(sk.X[n][i]) if x not in (sk.f.T, -sk.f.T)]
    return out


def bound(H, sh):
    return H.plow.get(sh, KEEP * sh[0])


def key(H, sh):
    """The order of the search: by the bound, but a shape with more numbers waits PEN a number (its proofs that there
    is nothing under a price are slow, and a program of fewer numbers is found sooner), one with the hint waits HINT
    less (a rule that shows a number most often shows one of its numbers, and the proofs with the hint are quick), and
    one whose time ran out waits LATE more every time (its solver goes on from where it stopped when its turn comes)."""
    return bound(H, sh) + PEN * sh[0] - HINT * sh[1] - GUIDE * (len(sh) > 2) + LATE * H.pslow.get(sh, 0)


def climb(H, sh, stop, cap, deadline, dep, short):
    """While the bound of a shape is no higher than stop: the ceiling STEP - 1 above the bound (no higher than cap), and
    when there is nothing under it, the bound above it; the cheapest program of the shape that answers everything
    heard (None if none was found before the deadline or the stop). Of a program that answers something heard wrongly,
    the beginnings up to its first wrong answers go into the formulas of the shape (H.pactive: every shape has its own,
as a proof that there is nothing under a price is harder the more beginnings it is over). Nothing under c without the hint is
    nothing under c for every shape with as many numbers or fewer, with the hint or not."""
    K, hint = sh[:2]
    sk = space(H, sh, dep, short)
    found = None
    while True:
        if found is None and (bound(H, sh) > stop or bound(H, sh) > cap):
            return None
        ceil = min(bound(H, sh) + STEP - 1, cap, TOP) if found is None else found.total - 1
        if found is None and DESCEND and len(sh) > 2:  # (stage 105: within the sketch, any program first, then
            ceil = min(cap, TOP)  # cheaper ones: no proof that nothing is cheaper before something is found)
        if ceil < bound(H, sh):
            return found
        m = sk.solve(ceil, deadline, sk.mode(hint) + guide(H, sh, sk))
        if m is None:
            H.pslow[sh] = H.pslow.get(sh, 0) + 1
            return found
        if m == "none":
            for o in shapes(H):
                if o == sh or (not hint and len(sh) < 3 and len(o) < 3 and o[0] <= K):
                    H.plow[o] = max(bound(H, o), ceil + 1)
            if found is not None or ceil >= TOP:
                return found
            continue
        bad = wrong(m, H)
        if bad:
            H.pactive.setdefault(sh, set()).update(sorted(bad, key=lambda n: dep[n])[:10])
            sk.add(sorted(H.pactive[sh]))
            continue
        found, m.key, m.hint, m.shape = m, K, hint, sh


def explain(H, deadline, log=lambda *a: None, short=SHORT):
    """The cheapest program found, over the shapes, that answers everything heard (None when time runs out first).
    The ceiling of the price rises from the bound of a shape (the least price not yet shown to have nothing): the
    shape with the lowest bound is searched, up to the next bound of another shape, so the shapes are gone through in
    the order of their prices (as guarded.py). The solver of a shape is kept, with what it learnt, from one ceiling to
    the next and from one call to the next. Once a program is found, a cheaper one is looked for no longer than it took
    to find it."""
    ready(H, log)
    dep = depths(H)
    best, t0, end = None, time.time(), deadline
    while time.time() < end:
        left = [sh for sh in shapes(H) if bound(H, sh) <= TOP and (best is None or bound(H, sh) < best.total)]
        if not left:
            break
        sh = min(left, key=lambda o: (key(H, o), o[0], not o[1]))
        others = [key(H, o) for o in left if o != sh]
        stop = min(others) - key(H, sh) + bound(H, sh) if others else TOP
        cap = best.total - 1 if best is not None else TOP
        lo = bound(H, sh)
        m = climb(H, sh, stop, cap, min(end, time.time() + PER * 2 ** min(H.pslow.get(sh, 0), 3)), dep, short)
        sk = H.psk[sh]
        log(f"    K={sh[0]}{' hint' if sh[1] else ''}{' sketch' if len(sh) > 2 else ''}: from {lo} to {bound(H, sh)}" + (f", price {m.total}" if m else "") +
            f", {len(sk.X)} beginnings, {sk.size} clauses ({time.time() - t0:.0f} s)")
        if m is not None and (best is None or m.total < best.total):
            if best is None:  # (a cheaper one is looked for no longer than it took to find this one: a rival that
                end = min(deadline, time.time() + max(PER, time.time() - t0))  # is cheaper is asked about anyway)
            best = m
    return best


def rival(m, H, deadline, log=lambda *a: None, tries=4):
    """A program that answers everything heard, costs at most SLACK more than m and parts from it after some story of
    at most 10 symbols: (the program, the story), or None."""
    import guarded
    sh = getattr(m, "shape", (getattr(m, "key", None), getattr(m, "hint", False)))
    sk = H.psk.get(sh)
    if sk is None or sk is not getattr(m, "sk", None) or not hasattr(m, "vals"):  # (the formulas were made anew)
        return None
    lits, vals, dep = [], m.vals, depths(H)
    for _ in range(tries):
        q = sk.f.var()
        sk.s.add_clause([-q] + [-x for x in vals])
        lits.append(q)
        while True:
            o = sk.solve(min(m.total + SLACK, TOP), deadline, sk.mode(m.hint) + lits)  # (a rival: not within the sketch)
            if not isinstance(o, Prog):
                return None
            bad = wrong(o, H)
            if not bad:
                break
            H.pactive.setdefault(sh, set()).update(sorted(bad, key=lambda n: dep[n])[:10])
            sk.add(sorted(H.pactive[sh]))
        w = guarded.parting(m, o)
        if w is not None:
            return o, w
        vals = o.vals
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
    done = 0  # (once the checks are passed, rivals are looked for on everything heard: sure only when there is none)
    while m is not None and asked < asks and time.time() < deadline and not (cap and m.total > cap):
        kind, w = "a check", None
        if row >= NEED:
            rv = rival(m, H, min(deadline, time.time() + 60), log) if done < LAST else None
            if rv is None:  # (none left, or LAST of them answered rightly: sure, unless the time ran out first)
                done = LAST + 1 if done == LAST or time.time() < deadline else done
                break
            kind, w, done = "a last rival", rv[1] + parts.story(syms, rng, max(0, 24 - len(rv[1]))), done + 1
        else:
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
            row += kind not in ("a rival", "a last rival")
            log(f"  asked {asked} ({kind}): answered rightly")
            continue
        row, done = 0, 0
        m = explain(H, deadline, log, short=short)
        log(f"  asked {asked} ({kind}): answered wrongly; kept {m}")
    if m is not None:
        m.sure = row >= NEED and done > LAST  # (the checks passed, and no rival left, or LAST of them answered)
    return m, asked, H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("family")
    ap.add_argument("--minutes", type=float, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ask", type=int, default=0, help="questions asked (0: only what was heard is explained)")
    ap.add_argument("--long", type=int, default=10, help="random stories of 60-120 symbols heard besides the 300 short ones")
    ap.add_argument("--short", type=int, default=SHORT, help="beginnings of at most so many symbols in the formulas at first")
    ap.add_argument("--intuit", default="", help="the network of intuit.py: its sketch is searched first (stage 104)")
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
    if a.intuit:
        import intuit
        H.sketch = intuit.sketch(intuit.load(a.intuit), H, random.Random(a.seed))
        if H.sketch is not None:
            p = H.sketch["ops"]
            print("sketch: K", H.sketch["K"], "| " + " | ".join(
                f"{x}: " + ", ".join(f"{NAMES[i]}{OPS[k]}:{p[q, i, k]:.2f}" for i in range(4) for k in range(1, len(OPS))
                                     if p[q, i, k] >= 0.2) for q, x in enumerate(syms)), f"({time.time() - t0:.1f} s)", flush=True)
    if a.ask:
        m = learn(syms, oracle, [], rng, asks=a.ask, deadline=t0 + a.minutes * 60, H=H,
                  log=lambda *x: print(*x, flush=True), short=a.short)[0]
    else:
        m = explain(H, t0 + a.minutes * 60, log=lambda *x: print(*x, flush=True), short=a.short)
    print(m, f"({time.time() - t0:.0f} s)", "sure" if m is not None and m.sure else "")
    if m is not None:
        for L in (20, 100, 500):
            tr = random.Random(1000 + L)
            seqs = [[tr.choice(syms) for _ in range(L)] for _ in range(300)]
            print(L, 100 * sum(m.run(s) == oracle(s) for s in seqs) / 300)


if __name__ == "__main__":
    main()
