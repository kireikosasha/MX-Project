"""The search of lists.py with a memory of the rules solved before (a prototype, one layer at a time).

From the machines of lists.py found on other pools, the list of commands of every symbol is kept up to the names of
its numbers and switches: 'always: A+1', 'if A>0: A-1, B+1'. On a new rule every symbol either takes a list from
this memory (with its numbers and switches named anew, as the solver chooses) or is said freely, as lists.py says it;
at most --free symbols are said freely. Nothing else changes: the same formulas, the same search, the same questions.

    python3 memory.py M5 FAMILY/family.py --key MACHINE.pkl --lib FOLDER... --results FILE... --out POOL --free 1
"""
import argparse, collections, importlib.util, itertools, os, pickle, random, re, sys, time

ap = argparse.ArgumentParser()
ap.add_argument("m5")
ap.add_argument("family")
ap.add_argument("--repo", required=True, help="the repository's research_m5 (for the pools of the rules)")
ap.add_argument("--key", required=True, help="a machine whose layer is searched (only its layer is taken)")
ap.add_argument("--lib", nargs="+", required=True, help="folders of pickled machines (sealed_run.py --save)")
ap.add_argument("--results", nargs="+", required=True, help="results files: only machines taken there are remembered")
ap.add_argument("--hand", nargs="*", default=[], help="folders of machines built by hand (remembered as they are)")
ap.add_argument("--out", required=True, help="the pool left out of the memory (the pool of the rule)")
ap.add_argument("--free", type=int, default=1)
ap.add_argument("--any", action="store_true", help="the first machine of the space is looked for at any price")
ap.add_argument("--top", type=int, default=0, help="only so many of the commonest lists are remembered (0: all)")
ap.add_argument("--asks", type=int, default=40)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--minutes", type=float, default=10)
a = ap.parse_args()
sys.path.insert(0, a.m5)
import guarded, lists
from pysat.card import CardEnc, EncType

POOLS = ("93", "95", "97", "98", "99")
pool = {n: p for p in POOLS for n in os.listdir(f"{a.repo}/sealed/stage{p}_families")}
taken = {}
for f in a.results:
    for line in open(f):
        m = re.match(r"(\d\d-[\w-]+) ", line)
        acc = re.search(r"length 20 / 100 / 500: ([\d.]+) / ([\d.]+) / ([\d.]+)", line)
        if m and acc:
            taken[m.group(1)] = float(acc.group(2)) >= 95


def template(m, x):
    """The list of symbol x of machine m with its numbers and switches as roles: (kinds of the number roles, sizes of
    the switch roles, rows); a row = (atoms, adds, sets, whole)."""
    N, nS = m.N, len(m.sizes)
    rows, nums, sws = [], [], []
    def nr(i):
        if i not in nums:
            nums.append(i)
        return nums.index(i)
    def sr(s):
        if s not in sws:
            sws.append(s)
        return sws.index(s)
    for g, d, e, w in m.rows[x]:
        atoms = []
        for t, v in sorted(g):
            if t < N:
                atoms.append(("num", nr(t), v))
            elif t < N + nS:
                atoms.append(("sw", sr(t - N), v))
            elif t < m.R:
                i, j = m.P[t - N - nS]
                atoms.append(("cmp", nr(i), nr(j), v))
            else:
                i, k = m.QT[t - m.R]
                atoms.append(("thr", nr(i), k, v))
        wh = None
        if w is not None:
            wh = ("pour", nr(w[1]), nr(w[2]), w[3]) if w[0] == "pour" else ("empty", nr(w[1])) if w[0] == "empty" else \
                (w[0], nr(w[1]), nr(w[2]))
        adds = tuple(sorted((nr(i), d[i]) for i in range(N) if d[i]))
        sets = tuple(sorted((sr(s), e[s] if e[s] == "next" else int(e[s])) for s in range(nS) if e[s] is not None))
        rows.append((tuple(atoms), adds, sets, wh))
    return (tuple(m.kinds[i] for i in nums), tuple(m.sizes[s] for s in sws), tuple(rows))


def body(rows, p, q):
    """The rows with number role i named p[i] and switch role s named q[s]."""
    def atom(x):
        if x[0] == "num":
            return ("num", p[x[1]], x[2])
        if x[0] == "sw":
            return ("sw", q[x[1]], x[2])
        if x[0] == "thr":
            return ("thr", p[x[1]], x[2], x[3])
        i, j, v = p[x[1]], p[x[2]], x[3]
        return ("cmp", i, j, v) if i < j else ("cmp", j, i, -v)
    def wh(w):
        if w is None:
            return None
        if w[0] == "pour":
            return ("pour", p[w[1]], p[w[2]], w[3])
        if w[0] == "even":
            return ("even",) + tuple(sorted((p[w[1]], p[w[2]])))
        return (w[0],) + tuple(p[i] for i in w[1:])
    return tuple((tuple(sorted(atom(x) for x in at)), tuple(sorted((p[i], dl) for i, dl in ad)),
                  tuple(sorted((q[s], str(v)) for s, v in st)), wh(w)) for at, ad, st, w in rows)


def canon(t):
    """The same list whatever the order its numbers and switches were named in."""
    kinds, sizes, rows = t
    best = None
    for p in itertools.permutations(range(len(kinds))):
        for q in itertools.permutations(range(len(sizes))):
            r = (tuple(kinds[p.index(i)] for i in range(len(kinds))), tuple(sizes[q.index(i)] for i in range(len(sizes))),
                 body(rows, list(p), list(q)))
            if best is None or repr(r) < repr(best):
                best = r
    return best


memory = collections.Counter()
remembered = 0
for d in a.lib + a.hand:
    for f in sorted(os.listdir(d)):
        if not f.endswith(".pkl"):
            continue
        name = f[:-4].replace(".in", "")
        try:
            m = pickle.load(open(f"{d}/{f}", "rb"))
        except Exception:
            continue
        if not isinstance(m, lists.ListMachine) or pool.get(name) in (None, a.out):
            continue
        if d not in a.hand and not taken.get(name, False):
            continue
        remembered += 1
        for x in range(len(m.syms)):
            memory[canon(template(m, x))] += 1
if a.top:
    memory = collections.Counter(dict(memory.most_common(a.top)))
m0 = pickle.load(open(a.key, "rb"))
KEY = tuple(m0.key)
lists.LAYERS = [KEY[:5]]
print(f"memory: {len(memory)} lists of {remembered} machines (pool {a.out} left out); at most {a.free} symbols said freely", flush=True)
spec = importlib.util.spec_from_file_location("family", a.family)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
syms, answer = list(mod.ALPHABET), mod.answer
if tuple(m0.syms) == tuple(syms):
    own = [canon(template(m0, x)) in memory for x in range(len(syms))]
    print("of the machine of --key, the lists in the memory:", dict(zip(syms, own)), flush=True)


class MemorySpace(lists.ListSpace):
    def add(self, nodes):
        if not getattr(self, "remembering", False):
            self.remembering = True
            self.remember()
        super().add(nodes)

    def remember(self):
        f, N, S, T, A = self.f, self.N, self.S, self.T, self.A
        nS, ROWS, VALS = len(S), lists.ROWS, lists.VALS
        FREE = [f.var() for _ in range(A)]
        inst = 0
        fits = []
        for t in memory:  # (the lists this layer can say)
            kinds, sizes, rows = t
            ok = len(kinds) <= N and len(sizes) <= nS and len(rows) <= ROWS
            for at, ad, st, w in rows:
                ok = ok and all(dl in self.DV for _, dl in ad)
                ok = ok and all(x[0] != "cmp" or self.P for x in at) and all(x[0] != "thr" or self.QT for x in at)
                ok = ok and (w is None or bool(self.W))
            if ok:
                fits.append(t)
        for x in range(A):
            ys = []
            for t in fits:
                kinds, sizes, rows = t
                seen = set()
                for p in itertools.permutations(range(N), len(kinds)):
                    for q in itertools.permutations(range(nS), len(sizes)):
                        if any(sizes[i] > S[q[i]] for i in range(len(sizes))):
                            continue
                        bd = body(rows, list(p), list(q))  # (roles named as the parts they are bound to)
                        if repr(bd) in seen:
                            continue
                        lits = []
                        good = True
                        for i in range(len(kinds)):
                            lits.append(self.KD[p[i]][lists.KINDS.index(kinds[i])])
                        for i in range(len(sizes)):
                            lits.append(self.SZ[q[i]][sizes[i] - 1])
                        for rr in range(ROWS):
                            if rr >= len(bd):
                                lits.append(-self.U[x][rr])
                                continue
                            at, ad, st, w = bd[rr]
                            lits.append(self.U[x][rr])
                            on = set()
                            for z in at:
                                if z[0] == "num":
                                    on.add((z[1], VALS.index(z[2])))
                                elif z[0] == "sw":
                                    on.add((N + z[1], z[2]))
                                elif z[0] == "cmp":
                                    if (z[1], z[2]) not in self.P:
                                        good = False
                                        break
                                    on.add((self.Q + self.P.index((z[1], z[2])), VALS.index(z[3])))
                                else:
                                    if (z[1], z[2]) not in self.QT:
                                        good = False
                                        break
                                    on.add((self.R + self.QT.index((z[1], z[2])), z[3]))
                            if not good:
                                break
                            for tt in range(T):
                                for vi, v in enumerate(self.L[x][rr][tt]):
                                    lits.append(v if (tt, vi) in on else -v)
                            dd = dict(ad)
                            for i in range(N):
                                lits.append(self.D[x][rr][i][self.DV.index(dd.get(i, 0))])
                            ss = dict(st)
                            for s in range(nS):
                                e = ss.get(s)
                                k = 0 if e is None else 1 if e == "next" else int(e) + 2
                                if k >= len(self.E[x][rr][s]):
                                    good = False
                                    break
                                lits.append(self.E[x][rr][s][k])
                            if not good:
                                break
                            if self.W:
                                if w is None:
                                    lits.append(self.M[x][rr][0])
                                elif w in self.W:
                                    lits.append(self.M[x][rr][self.W.index(w) + 1])
                                else:
                                    good = False
                                    break
                            elif w is not None:
                                good = False
                                break
                        if not good:
                            continue
                        seen.add(repr(bd))
                        y = f.var()
                        ys.append(y)
                        inst += 1
                        for v in lits:
                            f.add([-y, v])
            f.add(ys + [FREE[x]])
        if a.free == 0:
            for v in FREE:
                f.add([-v])
        elif a.free < A:
            enc = CardEnc.atmost(lits=FREE, bound=a.free, top_id=f.top, encoding=EncType.seqcounter)
            f.top = max(f.top, enc.nv)
            f.cl += enc.clauses
        print(f"    memory: {len(fits)} lists fit the layer, {inst} ways to name their parts over {A} symbols", flush=True)


MemorySpace.free = a.any


class Remembering(lists.Lists):
    def keys(self, wordy):
        return [KEY]

    def space(self, H, key, nodes, guess=False, low=0, avoid=None):
        return MemorySpace(H, key, nodes, avoid=avoid, guess=guess, low=low)


oracle = lambda w: str(answer(list(w)))
rng = random.Random(a.seed)
data = [(w, oracle(w)) for w in (tuple(rng.choice(syms) for _ in range(rng.randint(1, 4))) for _ in range(300))]
print("layer", lists.LISTS.say(KEY), flush=True)
t0 = time.time()
log = lambda *x: print(" ".join(str(v) for v in x), flush=True)
m, asked, H = guarded.learn(syms, oracle, data, rng, a.asks, t0 + a.minutes * 60, None, log, guarded.PER, 0, guarded.SHORT,
                            family=Remembering())
if m is None:
    print(f"nothing found; asked {asked}; {time.time() - t0:.0f} s")
    sys.exit()
print(f"{'' if m.sure else 'NOT SURE: '}{m}; asked {asked}; {time.time() - t0:.0f} s")
for L in (20, 100, 500):
    tr = random.Random(1000 + L)
    seqs = [[tr.choice(syms) for _ in range(L)] for _ in range(300)]
    print(L, 100 * sum(m.run(s) == oracle(s) for s in seqs) / 300, "%")
