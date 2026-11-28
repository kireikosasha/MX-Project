"""Does the space of lists.py hold a hand-built machine on the stories taught on? The numbers of a machine are named in
the order they first leave 0 (the space breaks that symmetry), so every renaming of the numbers is tried; the first
one the space holds is written to OUT. If none, a core of what the space refuses of the machine as given.
python3 core99.py M5 FAMILY MACHINE.pkl [OUT.pkl]"""
import importlib.util, itertools, pickle, random, sys
sys.path.insert(0, sys.argv[1])
import guarded, lists, parts
m0 = pickle.load(open(sys.argv[3], "rb"))
spec = importlib.util.spec_from_file_location("family", sys.argv[2])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
syms = list(mod.ALPHABET)
oracle = lambda w: str(mod.answer(list(w)))
rng = random.Random(0)
data = [(w, oracle(w)) for w in (tuple(rng.choice(syms) for _ in range(rng.randint(1, 4))) for _ in range(300))]
H = parts.Heard(syms, oracle([]))
for w, _ in data:
    H.add(list(w), [oracle(list(w[:i])) for i in range(1, len(w) + 1)])
dep = guarded.depths(H)
nodes = {n for n in range(len(H.parent)) if dep[n] <= guarded.SHORT}
lists.LAYERS = [tuple(m0.key[:5])]
sp = lists.ListSpace(H, tuple(m0.key), nodes, guess=True)
A, N, T = sp.A, sp.N, sp.T


def renamed(m, p):
    """Number i of m is number p[i] of the machine returned (no comparisons; the display reads numbers in order)."""
    assert not m.P
    def test(t):
        if t < N:
            return p[t]
        if t >= m.R:
            i, k = m.QT[t - m.R]
            return m.R + m.QT.index((p[i], k))
        return t
    def move(w):
        if w is None:
            return None
        if w[0] == "pour":
            return ("pour", p[w[1]], p[w[2]], w[3])
        if w[0] == "even":
            return ("even",) + tuple(sorted((p[w[1]], p[w[2]])))
        return (w[0],) + tuple(p[x] for x in w[1:])
    rows = [[(sorted((test(t), v) for t, v in g), tuple(d[p.index(i)] for i in range(N)), e, move(w)) for g, d, e, w in rs]
            for rs in m.rows]
    order = sorted(range(len(m.oread)), key=lambda k: test(m.oread[k]))
    oread = [test(m.oread[k]) for k in order]
    otab = {tuple([c[k] for k in order] + list(c[len(order):])): y for c, y in m.otab.items()}
    num = None if m.num is None else {y: [(p[j], g, o) for j, g, o in v] for y, v in m.num.items()}
    kinds = [m.kinds[p.index(i)] for i in range(N)]
    init = tuple(m.init[p.index(i)] for i in range(N))
    return lists.ListMachine(m.syms, m.key, kinds, m.sizes, rows, oread, otab, num, init, m.cost)


def literals(m):
    lit, name = [], {}
    def put(x, s):
        lit.append(x); name[abs(x)] = s
    for i in range(N):
        put(sp.KD[i][lists.KINDS.index(m.kinds[i])], f"kind {i}")
        if m.init[i] < len(sp.V0[i]):
            put(sp.V0[i][m.init[i]], f"start {i}")
        else:
            put(-sp.V0[i][0], f"start {i} above what may be said")
            put(sp.V0[i][0], f"start {i} above what may be said")
    for s in range(len(sp.S)):
        put(sp.SZ[s][m.sizes[s] - 1], f"size {s}")
    for a in range(A):
        for r in range(lists.ROWS):
            used = r < len(m.rows[a])
            put(sp.U[a][r] if used else -sp.U[a][r], f"{syms[a]} row {r} used {used}")
            if not used:
                continue
            g, d, e, w = m.rows[a][r]
            gd = dict(g)
            for t in range(T):
                for vi, x in enumerate(sp.L[a][r][t]):
                    val = (lists.VALS[vi] if (t < N or sp.Q <= t < sp.R) else vi)
                    on = t in gd and gd[t] == val
                    put(x if on else -x, f"{syms[a]} row {r} test {t} value {val} {on}")
            for i in range(N):
                put(sp.D[a][r][i][sp.DV.index(d[i])], f"{syms[a]} row {r} number {i} {d[i]:+d}")
            for s in range(len(sp.S)):
                put(sp.E[a][r][s][0 if e[s] is None else 1 if e[s] == "next" else e[s] + 2], f"{syms[a]} row {r} switch {s} {e[s]}")
            if sp.W:
                put(sp.M[a][r][0 if w is None else sp.W.index(w) + 1], f"{syms[a]} row {r} whole {w}")
    for k in range(sp.see):
        t = m.oread[k] if k < len(m.oread) else T
        put(sp.SL[k][t], f"display slot {k} reads {t}")
    return lit, name


found = None
for p in itertools.permutations(range(N)):
    m = renamed(m0, list(p))
    lit, name = literals(m)
    ok = sp.inc.solve(assumptions=lit)
    print("numbers renamed", p, "| in the space:", ok, "|", m)
    if ok and found is None:
        found = m
if found is None:
    lit, name = literals(m0)
    sp.inc.solve(assumptions=lit)
    print("a core:", sorted(name[abs(x)] for x in sp.inc.get_core() if "False" not in name[abs(x)]))
elif len(sys.argv) > 4:
    pickle.dump(found, open(sys.argv[4], "wb"))
    print("written", sys.argv[4].split("/")[-1])
