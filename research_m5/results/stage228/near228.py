"""A look before stage 228 (the dev part only, no rule): a skill read from examples instead of taught.

The reader blind of stage 202 kept its first 20 different strings for every question of the five sets of stage 188.
Here nothing is taught.  A memory holds (question, answer) pairs of a kind.  For a new question its nearest questions
of the memory are found by the vectors counted from the library, and the answer is chosen again among the kept
strings by

    logp + W * (how like the answers of the neighbours the string is) + U * (how like them its shape is)

    python -B near228.py MEM_FOLDER > look.txt
"""
import json
import os
import sys
import types

import numpy as np

M5 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..") + "/"
sys.path.insert(0, M5 + "results/stage201")
sys.path.insert(0, M5 + "results/stage188")
import kind201 as K  # noqa: E402
from decide188 import SETS, scores_of  # noqa: E402

MEM = sys.argv[1]
R = M5 + "results/stage188/data/"
args = types.SimpleNamespace(gold=R + "gold.json", text=[R + "other8-1", R + "other8-2"],
                             probes=[R + "other-probes-1.jsonl", R + "other-probes-2.jsonl"], parts=("dev",),
                             window=95_000_000)
asked = {a["uuid"]: a for a in K.asked_of(args)}
with open(R + "gold.json") as fh:
    gold = json.load(fh)
runs = {}
for n in (1, 2):
    with open(M5 + "results/stage202/data/runs/blind.o%d.jsonl" % n) as fh:
        for line in fh:
            r = json.loads(line)
            if r["part"] == "dev":
                runs[r["uuid"]] = r
k = np.load(M5 + "results/stage201/data/vectors/counted-00900.npz")
order = np.argsort(k["ids"], kind="stable")
ids, vec, cnt = k["ids"][order], k["vec"][order].astype(np.float32), k["cnt"][order].astype(np.float64)
vec /= np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-6)
idf = np.log(cnt.sum() / cnt)


def rows_of(w):
    at = np.minimum(np.searchsorted(ids, w), len(ids) - 1)
    return at[ids[at] == w]


def unit(v):
    return v / max(float(np.linalg.norm(v)), 1e-6)


def mean_of(texts, weigh):
    """One unit vector a string (zeros if no word of it has a vector) and whether it has one."""
    out, has = np.zeros((len(texts), vec.shape[1]), dtype=np.float32), np.zeros(len(texts), dtype=bool)
    for i, w in enumerate(K.ids_of(texts)):
        r = rows_of(w)
        if len(r):
            g = idf[r] if weigh else np.ones(len(r))
            out[i], has[i] = unit((vec[r] * g[:, None]).sum(0)), True
    return out, has


def shape_of(texts):
    """The shape of a string: how many words, a digit, capitals, how many letters."""
    out = np.zeros((len(texts), 4), dtype=np.float32)
    for i, t in enumerate(texts):
        ws = t.split()
        out[i] = (min(len(ws), 8) / 8.0, float(any(c.isdigit() for c in t)),
                  np.mean([w[:1].isupper() for w in ws]) if ws else 0.0, min(len(t), 40) / 40.0)
    return out


KINDS = ("re", "nq", "hotpot")
SHORT = {name: short for _, name, short in SETS} if len(SETS[0]) == 3 else None
memory = {}
for kind in KINDS:
    with open("%s/%s.json" % (MEM, kind)) as fh:
        rows = json.load(fh)
    memory[kind] = dict(q=[r["question"] for r in rows], a=[r["answer"] for r in rows])
    for way, weigh in (("mean", False), ("idf", True)):
        memory[kind]["q-" + way] = mean_of(memory[kind]["q"], weigh)[0]
    memory[kind]["a"], memory[kind]["a-has"] = mean_of(memory[kind]["a"], False)
    memory[kind]["s"] = shape_of([r["answer"] for r in rows])

keys = sorted(runs)
by_set = {}
for u in keys:
    by_set.setdefault(asked[u]["set"], []).append(u)
names = [name for _, name, _ in SETS]
short_of = {name: short for _, name, short in SETS}
print("the dev part: " + ", ".join("%s %d" % (short_of[n], len(by_set.get(n, []))) for n in names))
q_mean, _ = mean_of([asked[u]["question"] for u in keys], False)
q_idf, _ = mean_of([asked[u]["question"] for u in keys], True)
at = {u: i for i, u in enumerate(keys)}
cand = {}
for u in keys:
    top = runs[u]["top"]
    strings = [s for s, _ in top]
    v, has = mean_of(strings, False)
    cand[u] = dict(lp=np.array([l for _, l in top]), v=v, has=has, s=shape_of(strings),
                   right=np.array([scores_of(s, gold[u])[0] for s in strings]))


def likeness(u, kind, way, near, size):
    """How like the answers of the NEAR nearest questions of the first SIZE examples of a kind every kept string is:
    by the vectors, and by the shape."""
    m, c = memory[kind], cand[u]
    q = (q_mean if way == "mean" else q_idf)[at[u]]
    sims = m["q-" + way][:size] @ q
    best = np.argsort(-sims)[:near]
    best = best[m["a-has"][best]] if m["a-has"][best].any() else best
    like = (c["v"] @ m["a"][best].T).mean(1)
    like[~c["has"]] = like[c["has"]].mean() if c["has"].any() else 0.0
    shape = -np.abs(c["s"][:, None, :] - m["s"][best][None, :, :]).sum(2).mean(1)
    return like, shape


WAYS, NEARS, WS, US = ("mean", "idf"), (4, 16, 64), (0.0, 2.0, 4.0, 8.0, 16.0), (0.0, 1.0, 2.0, 4.0)
own = {"RelationExtraction": "re", "NaturalQuestionsShort": "nq", "HotpotQA": "hotpot"}
em = {}
for name, kind in own.items():
    for u in by_set[name]:
        c = cand[u]
        em.setdefault((name, "first"), []).append(c["right"][0])
        em.setdefault((name, "any"), []).append(c["right"].max())
        for way in WAYS:
            for near in NEARS:
                like, shape = likeness(u, kind, way, near, 256)
                for w in WS:
                    for v in US:
                        em.setdefault((name, way, near, w, v), []).append(
                            c["right"][int(np.argmax(c["lp"] + w * like + v * shape))])
pct = lambda xs: 100.0 * float(np.mean(xs))  # noqa: E731
for name in own:
    print("%-22s as it is %.1f; among the kept strings %.1f" % (name + ":", pct(em[name, "first"]),
                                                               pct(em[name, "any"])))
combos = [(way, near, w, v) for way in WAYS for near in NEARS for w in WS for v in US]
mid = {c: np.mean([pct(em[(name,) + c]) for name in own]) for c in combos}
first = np.mean([pct(em[name, "first"]) for name in own])
print("\nthe middle of the three sets with a memory of 256 examples of the kind: as it is %.1f" % first)
for way in WAYS:
    for near in NEARS:
        print("  %-4s %2d neighbours" % (way, near))
        for v in US:
            print("      shape %g:  " % v + ", ".join("W %g: %.1f" % (w, mid[way, near, w, v]) for w in WS))
best = max(combos, key=lambda c: mid[c])
print("\nthe best of %d: %s -> %.1f (as it is %.1f); by the set: %s" % (
    len(combos), best, mid[best], first,
    ", ".join("%s %.1f -> %.1f" % (own[n], pct(em[n, "first"]), pct(em[(n,) + best])) for n in own)))
# is the best an accident of 120 choices?  choose on the even questions, read on the odd ones, and the other way round
for a, b in ((0, 1), (1, 0)):
    half = {c: np.mean([pct(em[(n,) + c][a::2]) for n in own]) for c in combos}
    pick = max(combos, key=lambda c: half[c])
    print("chosen on half %d: %s; on the other half: as it is %.1f, chosen %.1f" % (
        a, pick, np.mean([pct(em[n, "first"][b::2]) for n in own]),
        np.mean([pct(em[(n,) + pick][b::2]) for n in own])))

# how much memory
way, near, w, v = best
print("\nthe size of the memory (the best choice above):")
for size in (16, 64, 256, 1000):
    row = []
    for name, kind in own.items():
        right = []
        for u in by_set[name]:
            like, shape = likeness(u, kind, way, min(near, size), size)
            right.append(cand[u]["right"][int(np.argmax(cand[u]["lp"] + w * like + v * shape))])
        row.append(pct(right))
    print("  %4d examples: %s; the middle %.1f" % (size, ", ".join("%s %.1f" % (own[n], x) for n, x in zip(own, row)),
                                                 np.mean(row)))

# one memory for all the kinds: no route, the neighbours themselves say the kind
pool = dict(q=np.concatenate([memory[kd]["q-" + way][:256] for kd in KINDS]),
            a=np.concatenate([memory[kd]["a"][:256] for kd in KINDS]),
            has=np.concatenate([memory[kd]["a-has"][:256] for kd in KINDS]),
            s=np.concatenate([memory[kd]["s"][:256] for kd in KINDS]),
            kind=np.repeat(np.arange(len(KINDS)), 256))
print("\none memory of 3 x 256 examples, no kind told (the best choice above):")
row = []
for name in names:
    right, same = [], []
    for u in by_set.get(name, []):
        c = cand[u]
        q = (q_mean if way == "mean" else q_idf)[at[u]]
        nb = np.argsort(-(pool["q"] @ q))[:near]
        if name in own:
            same.append(float(np.mean(pool["kind"][nb] == KINDS.index(own[name]))))
        nb = nb[pool["has"][nb]] if pool["has"][nb].any() else nb
        like = (c["v"] @ pool["a"][nb].T).mean(1)
        like[~c["has"]] = like[c["has"]].mean() if c["has"].any() else 0.0
        shape = -np.abs(c["s"][:, None, :] - pool["s"][nb][None, :, :]).sum(2).mean(1)
        right.append(c["right"][int(np.argmax(c["lp"] + w * like + v * shape))])
    firsts = pct([cand[u]["right"][0] for u in by_set[name]])
    row.append((firsts, pct(right)))
    print("  %-22s as it is %.1f, with the memory %.1f%s" % (
        name + ":", firsts, pct(right),
        "; neighbours of its own kind %.0f %%" % (100 * np.mean(same)) if same else " (no examples of this kind)"))
print("  the middle of five: as it is %.1f, with the memory %.1f" % (np.mean([r[0] for r in row]),
                                                                    np.mean([r[1] for r in row])))

# RelationExtraction alone: which questions change (the choice above, 256 and 1000 examples)
for size in (256, 1000):
    won = lost = 0
    for u in by_set["RelationExtraction"]:
        like, shape = likeness(u, "re", way, near, size)
        new = cand[u]["right"][int(np.argmax(cand[u]["lp"] + w * like + v * shape))]
        won += int(new > cand[u]["right"][0])
        lost += int(new < cand[u]["right"][0])
    print("RelationExtraction, %d examples: %d answers became right, %d became wrong, of 150" % (size, won, lost))
for w2, v2 in ((4.0, 0.0), (8.0, 0.0), (16.0, 0.0), (4.0, 1.0), (16.0, 1.0)):
    right = []
    for u in by_set["RelationExtraction"]:
        like, shape = likeness(u, "re", way, near, 256)
        right.append(cand[u]["right"][int(np.argmax(cand[u]["lp"] + w2 * like + v2 * shape))])
    print("RelationExtraction, 256 examples, W %g, shape %g: %.1f" % (w2, v2, pct(right)))
