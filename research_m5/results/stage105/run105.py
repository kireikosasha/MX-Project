# one rule, one arm: progs.py explains what was heard (300 short stories + 10 long, as progs.main), with no sketch,
# with the sketch of a network, or with the true sketch of the program (its moves and K: the ceiling of intuition)
import sys, os, random, time, pickle, importlib.util, argparse
ap = argparse.ArgumentParser()
ap.add_argument("code"); ap.add_argument("family"); ap.add_argument("mode")
ap.add_argument("--minutes", type=float, default=3); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
sys.path.insert(0, a.code)
import numpy as np, progs, parts, intuit
spec = importlib.util.spec_from_file_location("fam", os.path.join(a.family, "family.py"))
fam = importlib.util.module_from_spec(spec); spec.loader.exec_module(fam)
syms = list(fam.ALPHABET)
oracle = lambda w: str(fam.answer(list(w)))
rng = random.Random(a.seed)
H = parts.Heard(syms, oracle([]))
for _ in range(300):
    w = [rng.choice(syms) for _ in range(rng.randint(1, 4))]
    H.add(w, [oracle(w[:i]) for i in range(1, len(w) + 1)])
for _ in range(10):
    w = [rng.choice(syms) for _ in range(rng.randint(60, 120))]
    H.add(w, [oracle(w[:i]) for i in range(1, len(w) + 1)])
t0 = time.time()
if a.mode == "oracle":
    m0 = pickle.load(open(os.path.join(a.family, "prog.pkl"), "rb"))
    k, ops = intuit.labels(m0, len(syms))
    H.sketch = {"ops": ops.astype(float), "K": [max(1, k)], "pK": None, "trace": {}}
elif a.mode.startswith("otrace"):  # (the true moves, K, and the true numbers behind every beginning heard: otraceD only
    # behind those of at most D symbols)
    m0 = pickle.load(open(os.path.join(a.family, "prog.pkl"), "rb"))
    k, ops = intuit.labels(m0, len(syms))
    vals, dep = {0: m0.init}, {0: 0}
    deep = int(a.mode[6:] or 10 ** 6)
    for n in range(1, len(H.parent)):
        vals[n] = m0.step(vals[H.parent[n]], H.sym[n])
        dep[n] = dep[H.parent[n]] + 1
    H.sketch = {"ops": ops.astype(float), "K": [max(1, k)], "pK": None, "trace": {},
                "fix": {n: {i: v[i] for i in range(k)} for n, v in vals.items() if dep[n] <= deep}}
elif a.mode.startswith("net:"):
    H.sketch = intuit.sketch(intuit.load(a.mode[4:]), H, random.Random(a.seed))
if getattr(H, "sketch", None) is not None:
    p = H.sketch["ops"]
    print("sketch: K", H.sketch["K"], "| " + " | ".join(f"{x}: " + ", ".join(
        f"{progs.NAMES[i]}{progs.OPS[k]}:{p[q, i, k]:.2f}" for i in range(4) for k in range(1, len(progs.OPS)) if p[q, i, k] >= 0.2)
        for q, x in enumerate(syms)), f"({time.time() - t0:.1f} s)", flush=True)
first = [None]
def log(*x):
    s = " ".join(map(str, x))
    if "price" in s and first[0] is None: first[0] = time.time() - t0
    print(s, flush=True)
m = progs.explain(H, t0 + a.minutes * 60, log=log)
t = time.time() - t0
acc = None
if m is not None:
    tr = random.Random(1100)
    seqs = [[tr.choice(syms) for _ in range(100)] for _ in range(300)]
    acc = 100 * sum(m.run(s) == oracle(s) for s in seqs) / 300
print(m)
print(f"RESULT {os.path.basename(a.family)} {a.mode.split('/')[-1]} time {t:.0f} first {first[0] if first[0] is None else round(first[0])} "
      f"price {m.total if m is not None else None} acc100 {acc}", flush=True)
