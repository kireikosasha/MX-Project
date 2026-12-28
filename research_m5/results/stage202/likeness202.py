"""Stage 202, a look after the run (the dev part only, no rule): among the first strings the reader blind kept, is
the right one nearer to the words of the question by the vectors counted from the library?  Nothing is taught: the
answer is chosen again by logp + weight * likeness, for four kinds of likeness and six weights.

    python likeness202.py [VECTORS.npz] > logs/likeness-dev.txt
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

VEC = sys.argv[1] if len(sys.argv) > 1 else M5 + "results/stage201/data/vectors/counted-00900.npz"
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
k = np.load(VEC)
order = np.argsort(k["ids"], kind="stable")
ids, vec, cnt = k["ids"][order], k["vec"][order].astype(np.float32), k["cnt"][order].astype(np.float64)
vec /= np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-6)
idf = np.log(cnt.sum() / cnt)


def rows_of(w):
    at = np.minimum(np.searchsorted(ids, w), len(ids) - 1)
    return at[ids[at] == w]


keys = sorted(runs)
qrows = [rows_of(w) for w in K.ids_of([asked[u]["question"] for u in keys])]
print("the vectors: %s; %d questions of the dev part; a question has %.1f words with a vector" % (
    VEC.rsplit("/", 1)[1], len(keys), np.mean([len(q) for q in qrows])))
WEIGHTS = (0.0, 1.0, 2.0, 4.0, 8.0, 16.0)
WAYS = ("mean", "idf", "align", "align-idf")
em = {}
for u, q in zip(keys, qrows):
    top = runs[u]["top"]
    crows = [rows_of(w) for w in K.ids_of([s for s, _ in top])]
    lp = np.array([l for _, l in top])
    right = np.array([scores_of(s, gold[u])[0] for s, _ in top])
    sims = {w: np.zeros(len(top)) for w in WAYS}
    if len(q):
        qv, qw = vec[q], idf[q]
        qm = qv.mean(0)
        qi = (qv * qw[:, None]).sum(0) / qw.sum()
        for j, c in enumerate(crows):
            if not len(c):
                continue
            cv = vec[c]
            cm = cv.mean(0)
            sims["mean"][j] = float(qm @ cm) / max(np.linalg.norm(qm) * np.linalg.norm(cm), 1e-6)
            sims["idf"][j] = float(qi @ cm) / max(np.linalg.norm(qi) * np.linalg.norm(cm), 1e-6)
            best = (qv @ cv.T).max(1)  # every word of the question: its nearest word of the string
            sims["align"][j] = float(best.mean())
            sims["align-idf"][j] = float((best * qw).sum() / qw.sum())
    s = asked[u]["set"]
    em.setdefault((s, "first"), []).append(right[0])
    em.setdefault((s, "any"), []).append(right.max())
    for way in WAYS:
        for w in WEIGHTS:
            em.setdefault((s, way, w), []).append(right[int(np.argmax(lp + w * sims[way]))])
names = [name for _, name, _ in SETS]
for s in names + ["the middle"]:
    def val(key):
        if s == "the middle":
            return float(np.mean([100 * np.mean(em[(n,) + key]) for n in names]))
        return 100 * float(np.mean(em[(s,) + key]))
    print("%-22s as it is %.1f; among the kept strings %.1f" % (s + ":", val(("first",)), val(("any",))))
    for way in WAYS:
        print("    %-10s %s" % (way, ", ".join("%g: %.1f" % (w, val((way, w))) for w in WEIGHTS)))
