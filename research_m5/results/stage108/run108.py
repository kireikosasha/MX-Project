# one rule, one arm: progs.py explains what was heard (300 short stories + 10 long, as progs.main), with no sketch,
# with the sketch of a network, or with the true sketch of the program (its moves and K: the ceiling of intuition)
import sys, os, random, time, pickle, importlib.util, argparse
ap = argparse.ArgumentParser()
ap.add_argument("code"); ap.add_argument("family"); ap.add_argument("mode")
ap.add_argument("--minutes", type=float, default=3); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--data", default="long", help="long: 10 random stories of 60-120 symbols; runs: experiments, one story "
                "x^6 y^6 x^3 y^3 for every two symbols and x^12 for every symbol (as questions: at most 36)")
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
if a.data == "long":
    for _ in range(10):
        w = [rng.choice(syms) for _ in range(rng.randint(60, 120))]
        H.add(w, [oracle(w[:i]) for i in range(1, len(w) + 1)])
else:
    for x in syms:
        for y in syms:
            w = [x] * 12 if x == y else [x] * 6 + [y] * 6 + [x] * 3 + [y] * 3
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
    rest = a.mode[6:]
    every = int(rest[5:]) if rest.startswith("every") else 0  # (otraceevery10: values only every 10th symbol of a story)
    ends = rest == "ends"  # (otraceends: values only at the ends of the stories heard)
    deep = 10 ** 6 if (every or ends or not rest) else int(rest)
    for n in range(1, len(H.parent)):
        vals[n] = m0.step(vals[H.parent[n]], H.sym[n])
        dep[n] = dep[H.parent[n]] + 1
    H.sketch = {"ops": ops.astype(float), "K": [max(1, k)], "pK": None, "trace": {},
                "fix": {n: {i: v[i] for i in range(k)} for n, v in vals.items() if dep[n] <= deep
                        and (not every or dep[n] % every == 0) and (not ends or n not in set(H.parent))}}
elif a.mode.startswith("oimag:"):  # (stage 107: the true sketch, and the values the imagination network says along the
    # long stories heard when given that sketch, where it is sure)
    import torch, imagine
    torch.set_num_threads(1)
    m0 = pickle.load(open(os.path.join(a.family, "prog.pkl"), "rb"))
    k, ops = intuit.labels(m0, len(syms))
    net = imagine.load(a.mode[6:])
    ws, shown = intuit.heard_stories(H, random.Random(a.seed))
    _, numeric = intuit.encode_shown(syms, ws, shown)
    wl, sl, nl = intuit.long_heard(H)
    xl, _ = intuit.encode_shown(syms, wl, sl, intuit.LONGLEN, numeric, intuit.encode_shown.words)
    with torch.no_grad():
        tmo = torch.from_numpy(intuit.terms_of(m0, len(syms))[None]).float() if hasattr(intuit, "terms_of") else None
        pr = torch.softmax(net(torch.from_numpy(xl[None]), torch.tensor([numeric], dtype=torch.uint8),
                               torch.from_numpy(ops[None]).float(), tmo), -1)[0].numpy()
    fix = {}
    for s_, nodes in enumerate(nl):
        for t, n in enumerate(nodes):
            for i in range(k):
                c = int(pr[s_, t, i].argmax())
                if pr[s_, t, i, c] >= intuit.FIXP and 1 < c < intuit.NV - 1:
                    fix.setdefault(n, {})[i] = c + intuit.VMIN - 2
    vals = {0: m0.init}
    for n in range(1, len(H.parent)):
        vals[n] = m0.step(vals[H.parent[n]], H.sym[n])
    tot = sum(len(d) for d in fix.values())
    good = sum(1 for n, d in fix.items() for i, v in d.items() if vals[n][i] == v)
    print(f"fix: {tot} values on {len(fix)} beginnings, {sum(1 for d in fix.values() for v in d.values() if v != 0)} not 0; "
          f"right {good}", flush=True)
    H.sketch = {"ops": ops.astype(float), "K": [max(1, k)], "pK": None, "trace": {}, "fix": fix}
elif a.mode.startswith("net:"):
    H.sketch = intuit.sketch(intuit.load(a.mode[4:]), H, random.Random(a.seed))
    fx = (H.sketch or {}).get("fix") or {}
    if fx:  # (a check after the run only: how many of the values given are those of the program itself)
        m0 = pickle.load(open(os.path.join(a.family, "prog.pkl"), "rb"))
        vals = {0: m0.init}
        for n in range(1, len(H.parent)):
            vals[n] = m0.step(vals[H.parent[n]], H.sym[n])
        tot = sum(len(d) for d in fx.values())
        good = sum(1 for n, d in fx.items() for i, v in d.items() if i < len(vals[n]) and vals[n][i] == v)
        nz = sum(1 for d in fx.values() for v in d.values() if v != 0)
        print(f"fix: {tot} values on {len(fx)} beginnings, {nz} not 0; equal to the program's own (same order) {good}", flush=True)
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
print(f"RESULT {os.path.basename(a.family)} {a.mode.split('/')[-1]}/{a.data} time {t:.0f} first {first[0] if first[0] is None else round(first[0])} "
      f"price {m.total if m is not None else None} acc100 {acc}", flush=True)
