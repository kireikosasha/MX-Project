"""The search of lists.py inside a sketch given beforehand (an oracle check, not a learner).

A sketch says of a machine only who touches what: which numbers are kept and of what kind, how many values every
switch has, which numbers every symbol moves, which tests it reads, which switches it sets, and which tests the display
reads. Nothing of the values: no guard, no step, no order of commands, no table of the display. It is taken from a
machine found before (a pickle of sealed_run.py --save) or written by hand (a .py file with SKETCH = {...}).

    python3 sketch.py M5 FAMILY/family.py --sketch MACHINE.pkl|SKETCH.py [--plain] [--minutes 10]

--plain: the same layer alone, without the sketch (what the sketch is compared with).
"""
import argparse, importlib.util, pickle, random, sys, time

ap = argparse.ArgumentParser()
ap.add_argument("m5")
ap.add_argument("family")
ap.add_argument("--sketch", required=True)
ap.add_argument("--plain", action="store_true")
ap.add_argument("--level", default="full", choices=("full", "moves", "parts", "share"),
                help="full: all of the sketch; moves: who moves what only (no reads); parts: the parts kept only; "
                     "share: only which two symbols touch no part in common, and which symbols move nothing the "
                     "display reads (nothing of the parts themselves: what may be seen from outside)")
ap.add_argument("--asks", type=int, default=40)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--minutes", type=float, default=10)
a = ap.parse_args()
sys.path.insert(0, a.m5)
import guarded, lists
from guarded import moved


def of_machine(m):
    N, S = m.N, len(m.sizes)
    sk = {"key": tuple(m.key), "kinds": list(m.kinds), "sizes": list(m.sizes), "moves": [], "reads": [], "sets": [],
          "oreads": sorted(m.oread)}
    for rows in m.rows:
        mv, rd, st = set(), set(), set()
        for g, d, e, w in rows:
            rd |= {t for t, _ in g}
            mv |= {i for i in range(N) if d[i]}
            if w is not None:
                mv |= set(moved(w)) | ({w[2]} if w[0] == "copy" else set())
            st |= {s for s in range(S) if e[s] is not None}
        sk["moves"].append(sorted(mv))
        sk["reads"].append(sorted(rd))
        sk["sets"].append(sorted(st))
    # (for the level 'share': the parts a symbol touches, numbers 0..N-1 and switches N.., and those the display reads)
    part = lambda t: [t] if t < N + S else list(m.P[t - N - S]) if t < m.R else [m.QT[t - m.R][0]]
    sk["touch"] = [sorted(set(mv) | {N + s for s in st} | {i for t in rd for i in part(t)})
                   for mv, rd, st in zip(sk["moves"], sk["reads"], sk["sets"])]
    sk["mover"] = [sorted(set(mv) | {N + s for s in st}) for mv, st in zip(sk["moves"], sk["sets"])]
    sk["shown"] = sorted({i for t in m.oread for i in part(t)} | ({j for v in m.num.values() for j, _, _ in v} if m.num else set()))
    return sk


if a.sketch.endswith(".pkl"):
    m0 = pickle.load(open(a.sketch, "rb"))
    assert isinstance(m0, lists.ListMachine), type(m0)
    SK = of_machine(m0)
    print("the machine the sketch is of:", m0)
else:
    spec = importlib.util.spec_from_file_location("sk", a.sketch)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    SK = mod.SKETCH
KEY = tuple(SK["key"])
lists.LAYERS = [KEY[:5]]


class SketchSpace(lists.ListSpace):
    share = None

    def add(self, nodes):
        if not getattr(self, "sketched", False):
            self.sketched = True
            f, N, S, T = self.f, self.N, self.S, self.T
            if a.level == "share":
                self.share()
                return super().add(nodes)
            for i in range(N):
                f.add([self.KD[i][lists.KINDS.index(SK["kinds"][i])]])
            for s in range(len(S)):
                f.add([self.SZ[s][SK["sizes"][s] - 1]])
            if a.level != "parts":
                for x in range(self.A):
                    for r in range(lists.ROWS):
                        for i in range(N):
                            if i not in SK["moves"][x]:
                                f.add([self.D[x][r][i][1]])
                        for k, w in enumerate(self.W):
                            touched = set(moved(w)) | ({w[2]} if w[0] == "copy" else set())
                            if not touched <= set(SK["moves"][x]):
                                f.add([-self.M[x][r][k + 1]])
                        for s in range(len(S)):
                            if s not in SK["sets"][x]:
                                f.add([self.E[x][r][s][0]])
                        if a.level == "full":
                            for t in range(T):
                                if t not in SK["reads"][x]:
                                    for v in self.L[x][r][t]:
                                        f.add([-v])
                if a.level == "full":
                    for t in range(T):
                        if t not in SK["oreads"]:
                            for k in range(self.see):
                                f.add([-self.SL[k][t]])
        super().add(nodes)


def share(self):
    """Two symbols that touch no part in common in the machine of the sketch touch none in common here; a symbol that
    moves nothing the display reads there moves nothing it reads here. Which part is which is left open."""
    f, N, S, T, A = self.f, self.N, self.S, self.T, self.A
    nS = len(S)
    part = lambda t: [t] if t < N + nS else list(self.P[t - self.Q]) if t < self.R else [self.QT[t - self.R][0]]
    TO = [[f.var() for _ in range(N + nS)] for _ in range(A)]  # (symbol x touches part i)
    MO = [[f.var() for _ in range(N + nS)] for _ in range(A)]  # (symbol x moves part i)
    SH = [f.var() for _ in range(N + nS)]  # (the display reads part i)
    for x in range(A):
        for r in range(lists.ROWS):
            for i in range(N):
                for j, delta in enumerate(self.DV):
                    if delta:
                        f.add([-self.D[x][r][i][j], MO[x][i]])
            for k, w in enumerate(self.W):
                for i in set(moved(w)) | ({w[2]} if w[0] == "copy" else set()):
                    f.add([-self.M[x][r][k + 1], MO[x][i]])
            for s in range(nS):
                for v in self.E[x][r][s][1:]:
                    f.add([-v, MO[x][N + s]])
            for t in range(T):
                for v in self.L[x][r][t]:
                    for i in part(t):
                        f.add([-v, TO[x][i]])
        for i in range(N + nS):
            f.add([-MO[x][i], TO[x][i]])
    for k in range(self.see):
        for t in range(T):
            for i in part(t):
                f.add([-self.SL[k][t], SH[i]])
    if self.numeric:
        for l in self.NV:
            for slot in l:
                for j in range(N):
                    f.add([-slot[2 * j], SH[j]])
                    f.add([-slot[2 * j + 1], SH[j]])
    n = 0
    for x in range(A):
        for y in range(x + 1, A):
            if not set(SK["touch"][x]) & set(SK["touch"][y]):
                n += 1
                for i in range(N + nS):
                    f.add([-TO[x][i], -TO[y][i]])
        if not set(SK["mover"][x]) & set(SK["shown"]):
            n += 1
            for i in range(N + nS):
                f.add([-MO[x][i], -SH[i]])
    print(f"share: {n} things said", flush=True)


SketchSpace.share = share


class Sketched(lists.Lists):
    def keys(self, wordy):
        return [KEY]

    def space(self, H, key, nodes, guess=False, low=0, avoid=None):
        return (lists.ListSpace if a.plain else SketchSpace)(H, key, nodes, avoid=avoid, guess=guess, low=low)


spec = importlib.util.spec_from_file_location("family", a.family)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
syms, answer = list(mod.ALPHABET), mod.answer
oracle = lambda w: str(answer(list(w)))
rng = random.Random(a.seed)
data = [(w, oracle(w)) for w in (tuple(rng.choice(syms) for _ in range(rng.randint(1, 4))) for _ in range(300))]
if a.level == "share" and not a.plain:
    pairs_ = [(syms_[x], syms_[y]) for x in range(len(SK["touch"])) for y in range(x + 1, len(SK["touch"]))
              if not set(SK["touch"][x]) & set(SK["touch"][y])] if (syms_ := m0.syms) else []
    print("share: no part in common:", pairs_, "| move nothing shown:",
          [syms_[x] for x in range(len(syms_)) if not set(SK["mover"][x]) & set(SK["shown"])], flush=True)
print("layer", lists.LISTS.say(KEY), "| plain" if a.plain else f"| sketch ({a.level}): kinds {SK['kinds']}, sizes {SK['sizes']}, "
      f"moves {dict(zip(syms, SK['moves']))}, reads {dict(zip(syms, SK['reads']))}, sets {dict(zip(syms, SK['sets']))}, "
      f"display reads {SK['oreads']}", flush=True)
t0 = time.time()
first = []


def log(*x):
    s = " ".join(str(v) for v in x)
    if "price" in s and ", 0 wrong" in s and not first:
        first.append(time.time() - t0)
    print(s, flush=True)


m, asked, H = guarded.learn(syms, oracle, data, rng, a.asks, t0 + a.minutes * 60, None, log, guarded.PER, 0, guarded.SHORT,
                            family=Sketched())
if m is None:
    print(f"nothing found; asked {asked}; {time.time() - t0:.0f} s")
    sys.exit()
print(f"{'' if m.sure else 'NOT SURE: '}{m}; asked {asked}; the first machine that answers all heard after "
      f"{first[0] if first else -1:.0f} s; {time.time() - t0:.0f} s")
for L in (20, 100, 500):
    tr = random.Random(1000 + L)
    seqs = [[tr.choice(syms) for _ in range(L)] for _ in range(300)]
    print(L, 100 * sum(m.run(s) == oracle(s) for s in seqs) / 300, "%")
