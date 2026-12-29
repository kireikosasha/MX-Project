"""A look before stage 228 (the dev part only, no rule): one wide memory of questions and answers, no kind told.

The memory: the training file of SQuAD (the school of the home), 6000 questions of NaturalQuestionsShort, 6000 of
HotpotQA, the 1008 of the school of RelationExtraction.  For a set of stage 188 the memory is read WITHOUT the
examples of its own set: does a wide memory of other questions say the kind of the answer?


The reader blind of stage 202 kept its first 20 different strings for every question of the five sets of stage 188.
Here nothing is taught.  A memory holds (question, answer) pairs of a kind.  For a new question its nearest questions
of the memory are found by the vectors counted from the library, and the answer is chosen again among the kept
strings by

    logp + W * (how like the answers of the neighbours the string is) + U * (how like them its shape is)

    python -I -B wide228.py MEM_FOLDER SQUAD_TRAIN > look.txt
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


names = [name for _, name, _ in SETS]
short_of = {name: short for short, name, _ in SETS}
parts = {}
with open(sys.argv[2], encoding="utf-8") as fh:
    rows = [(" ".join(qa["question"].split()), qa["answers"][0]["text"]) for art in json.load(fh)["data"]
            for par in art["paragraphs"] for qa in par["qas"] if qa["answers"] and qa["question"].strip()]
parts["squad"] = rows
for kind in ("re", "nq", "hotpot"):
    with open("%s/%s.json" % (MEM, kind)) as fh:
        parts[kind] = [(r["question"], r["answer"]) for r in json.load(fh)]
mem = {}
for kind, rows in parts.items():
    a, has = mean_of([r[1] for r in rows], False)
    mem[kind] = dict(mean=mean_of([r[0] for r in rows], False)[0], idf=mean_of([r[0] for r in rows], True)[0], a=a,
                     has=has, s=shape_of([r[1] for r in rows]))
    print("the memory: %s %d questions, %d answers with a vector" % (kind, len(rows), int(has.sum())), flush=True)
keys = sorted(runs)
by_set = {}
for u in keys:
    by_set.setdefault(asked[u]["set"], []).append(u)
q = dict(mean=mean_of([asked[u]["question"] for u in keys], False)[0],
         idf=mean_of([asked[u]["question"] for u in keys], True)[0])
at = {u: i for i, u in enumerate(keys)}
cand = {}
for u in keys:
    top = runs[u]["top"]
    strings = [s for s, _ in top]
    v, has = mean_of(strings, False)
    cand[u] = dict(lp=np.array([l for _, l in top]), v=v, has=has, s=shape_of(strings),
                   right=np.array([scores_of(s, gold[u])[0] for s in strings]))
pct = lambda xs: 100.0 * float(np.mean(xs))  # noqa: E731
WAYS, NEARS, WS, US = ("mean", "idf"), (4, 16, 64), (2.0, 4.0, 8.0), (0.0, 1.0)
combos = [(way, near, w, v) for way in WAYS for near in NEARS for w in WS for v in US]
MEMS = (("squad alone", ("squad",)), ("all but its own set", ("squad", "re", "nq", "hotpot")),
        ("all, its own set too", ("squad", "re", "nq", "hotpot")))
for title, kinds in MEMS:
    em = {}
    for name in names:
        own = short_of[name]
        use = [kd for kd in kinds if kd != own or title.startswith("all, its")]
        m = {f: np.concatenate([mem[kd][f] for kd in use]) for f in ("mean", "idf", "a", "has", "s")}
        us = by_set[name]
        rows = np.array([at[u] for u in us])
        for way in WAYS:
            sims = q[way][rows] @ m[way].T
            order = np.argsort(-sims, axis=1)[:, :max(NEARS)]
            for near in NEARS:
                for i, u in enumerate(us):
                    c = cand[u]
                    nb = order[i, :near]
                    nb = nb[m["has"][nb]] if m["has"][nb].any() else nb
                    like = (c["v"] @ m["a"][nb].T).mean(1)
                    like[~c["has"]] = like[c["has"]].mean() if c["has"].any() else 0.0
                    shape = -np.abs(c["s"][:, None, :] - m["s"][nb][None, :, :]).sum(2).mean(1)
                    for w in WS:
                        for v in US:
                            em.setdefault((name, way, near, w, v), []).append(
                                c["right"][int(np.argmax(c["lp"] + w * like + v * shape))])
        em[name, "first"] = [cand[u]["right"][0] for u in us]
    first = np.mean([pct(em[n, "first"]) for n in names])
    mid = {c: np.mean([pct(em[(n,) + c]) for n in names]) for c in combos}
    best = max(combos, key=lambda c: mid[c])
    print("\nthe memory: %s.  The middle of the five sets: as it is %.1f; the best of %d choices %s: %.1f; the worst "
          "%.1f; the middle choice %.1f" % (title, first, len(combos), best, mid[best], min(mid.values()),
                                            float(np.median(list(mid.values())))))
    print("    by the set (as it is -> the best choice): " + ", ".join(
        "%s %.1f -> %.1f" % (short_of[n], pct(em[n, "first"]), pct(em[(n,) + best])) for n in names))
    for a, b in ((0, 1), (1, 0)):
        half = {c: np.mean([pct(em[(n,) + c][a::2]) for n in names]) for c in combos}
        pick = max(combos, key=lambda c: half[c])
        print("    chosen on half %d: %s; on the other half: as it is %.1f, chosen %.1f" % (
            a, pick, np.mean([pct(em[n, "first"][b::2]) for n in names]),
            np.mean([pct(em[(n,) + pick][b::2]) for n in names])))
