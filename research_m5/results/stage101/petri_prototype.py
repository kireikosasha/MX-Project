"""The search of lists.py where a symbol is a transition of a Petri net (a prototype, one layer at a time).

A person's rule of quantities is mostly this: a symbol takes so many from some piles and puts so many on others, and
does nothing when a pile it takes from holds too few (Petri 1962). So the guard is not chosen apart from the command:
a symbol has one command, and its guard only says 'there is enough' of counts (those it takes from, or looks at). No
'if empty', no 'else', no switch, no whole move. At most --free symbols are said freely, as lists.py says them.

    python3 petri.py M5 FAMILY/family.py --key MACHINE.pkl [--free 0] [--minutes 10]
"""
import argparse, importlib.util, pickle, random, sys, time

ap = argparse.ArgumentParser()
ap.add_argument("m5")
ap.add_argument("family")
ap.add_argument("--key", default="", help="a machine whose layer is searched (only its layer is taken); without it, all layers")
ap.add_argument("--free", type=int, default=0)
ap.add_argument("--level", type=int, default=0, help="0: one command, a guard of 'enough' only; 1: a command may also "
                "read what it changes (a count it adds to, as 'fewer than k'; a switch it sets), and make a whole move; "
                "2: and a second command for when the first is not done")
ap.add_argument("--rows", action="store_true", help="the formulas hold only as many commands as the level lets a symbol have")
ap.add_argument("--nets", default="", help="e.g. 2,3: instead of the layers of lists.py, one layer for every number of "
                "numbers named: a switch of 2, whole moves of the first kind, small numbers")
ap.add_argument("--any", action="store_true", help="the first machine of a layer is looked for at any price (a layer "
                "that holds none is dropped after one call)")
ap.add_argument("--tight", action="store_true", help="'at least k' only of a count the command takes exactly k from "
                "(the weight of an arc); looking without taking only as 'above 0'")
ap.add_argument("--round", type=float, default=0, help="seconds a round may take once a machine answers everything heard")
ap.add_argument("--numeric", action="store_true", help="where the answers hold numbers, only layers that show numbers")
ap.add_argument("--one2", action="store_true", help="at level 2, at most one symbol has a second command")
ap.add_argument("--asks", type=int, default=40)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--minutes", type=float, default=10)
a = ap.parse_args()
sys.path.insert(0, a.m5)
import guarded, lists
from pysat.card import CardEnc, EncType

if a.round:
    guarded.ROUND = a.round
if a.rows:
    assert a.free == 0
    lists.ROWS = 2 if a.level >= 2 else 1
if a.nets:
    lists.LAYERS = [(int(n), (2,), 1, 0, 2) for n in a.nets.split(",")]
KEY = None
if a.key:
    KEY = tuple(pickle.load(open(a.key, "rb")).key)
    lists.LAYERS = [KEY[:5]]


class PetriSpace(lists.ListSpace):
    def add(self, nodes):
        if not getattr(self, "petri", False):
            self.petri = True
            f, N, S, T, A = self.f, self.N, self.S, self.T, self.A
            FREE = [f.var() for _ in range(A)]
            rows = 2 if a.level >= 2 else 1
            for x in range(A):
                fr = FREE[x]
                if rows < lists.ROWS:
                    f.add([fr, -self.U[x][rows]])  # (one command; at level 2, two)
                for r in range(rows):
                    L = self.L[x][r]
                    for t in range(T):
                        if t < N:
                            f.add([fr, -L[t][0]])  # (no 'below 0', no 'is 0')
                            f.add([fr, -L[t][1]])
                            f.add([fr, -L[t][2], self.KD[t][1]])  # ('above 0' of a count only)
                        elif t >= self.R:  # ('fewer than k': only of a count this command adds to, from level 1)
                            i, k = self.QT[t - self.R]
                            if a.tight:
                                f.add([fr, -L[t][1], self.D[x][r][i][self.DV.index(-k)]])
                            if a.level >= 1:
                                f.add([fr, -L[t][0]] + [self.D[x][r][i][j] for j, dl in enumerate(self.DV) if dl > 0])
                            else:
                                f.add([fr, -L[t][0]])
                        elif t < N + len(S):  # (a switch: only one this command sets, from level 1)
                            s = t - N
                            for v in L[t]:
                                f.add([fr, -v] + ([-self.E[x][r][s][0]] if a.level >= 1 else []))
                        else:
                            for v in L[t]:  # (no comparison)
                                f.add([fr, -v])
                    if a.level < 1:
                        for s in range(len(S)):
                            f.add([fr, self.E[x][r][s][0]])
                        if self.W:
                            f.add([fr, self.M[x][r][0]])
            if a.one2 and lists.ROWS > 1:
                for x in range(A):
                    for y in range(x + 1, A):
                        f.add([-self.U[x][1], -self.U[y][1]])
            if a.free == 0:
                for v in FREE:
                    f.add([-v])
            elif a.free < A:
                enc = CardEnc.atmost(lits=FREE, bound=a.free, top_id=f.top, encoding=EncType.seqcounter)
                f.top = max(f.top, enc.nv)
                f.cl += enc.clauses
        super().add(nodes)


PetriSpace.free = a.any


class Petri(lists.Lists):
    def keys(self, wordy):
        if KEY:
            return [KEY]
        ks = super().keys(wordy)
        return [k for k in ks if k[5]] if a.numeric and wordy else ks

    def space(self, H, key, nodes, guess=False, low=0, avoid=None):
        return PetriSpace(H, key, nodes, avoid=avoid, guess=guess, low=low)


spec = importlib.util.spec_from_file_location("family", a.family)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
syms, answer = list(mod.ALPHABET), mod.answer
oracle = lambda w: str(answer(list(w)))
rng = random.Random(a.seed)
data = [(w, oracle(w)) for w in (tuple(rng.choice(syms) for _ in range(rng.randint(1, 4))) for _ in range(300))]
print("layer", lists.LISTS.say(KEY) if KEY else "all", f"| every symbol a transition (level {a.level}), but {a.free} said freely", flush=True)
t0 = time.time()
log = lambda *x: print(" ".join(str(v) for v in x), flush=True)
m, asked, H = guarded.learn(syms, oracle, data, rng, a.asks, t0 + a.minutes * 60, None, log, guarded.PER, 0, guarded.SHORT,
                            family=Petri())
if m is None:
    print(f"nothing found; asked {asked}; {time.time() - t0:.0f} s")
    sys.exit()
print(f"{'' if m.sure else 'NOT SURE: '}{m}; asked {asked}; {time.time() - t0:.0f} s")
for L in (20, 100, 500):
    tr = random.Random(1000 + L)
    seqs = [[tr.choice(syms) for _ in range(L)] for _ in range(300)]
    print(L, 100 * sum(m.run(s) == oracle(s) for s in seqs) / 300, "%")
