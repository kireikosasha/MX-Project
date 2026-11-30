# is a hidden number seen at all in the stories a dream is read from? ablate it (its moves set to keep) and see
# whether any answer of the 32 stories changes; and the same on longer stories and on runs of one symbol
import sys, random, copy
sys.path.insert(0, "/home/user/MX-Project/research_m5")
import intuit
rng = random.Random(7)
def answers(m, ws):
    return [[m.run(w[:i]) for i in range(len(w) + 1)] for w in ws]
def ablate(m, i):
    m2 = copy.copy(m)
    m2.blocks = [[(g, t, [0 if j == i else o for j, o in enumerate(ops)]) for g, t, ops in rows] for rows in m.blocks]
    return m2
tot = {}
for _ in range(600):
    r = intuit.dream(rng)
    if r is None: continue
    x, numeric, k, ops, hint, m, tr = r
    syms = m.syms
    sets = {"32 random <=10": intuit.stories(rng, syms),
            "32 random <=4": intuit.stories(rng, syms, longest=4),
            "32 random <=30": intuit.stories(rng, syms, longest=30),
            "runs a^n b^m": [[a] * rng.randint(1, 6) + [b] * rng.randint(1, 6) for a in syms for b in syms][:32]}
    for i in range(1 if hint else 0, m.K):
        if not any(r_[2][i] for rows in m.blocks for r_ in rows): continue
        for name, ws in sets.items():
            seen = answers(m, ws) != answers(ablate(m, i), ws)
            tot.setdefault(name, []).append(seen)
for name, v in tot.items():
    print(f"{name}: a moved number other than the one shown matters in {sum(v)}/{len(v)} = {sum(v)/len(v):.2f}")
