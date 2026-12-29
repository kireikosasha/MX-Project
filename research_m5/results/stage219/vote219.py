"""Stage 219, a look before it was named, on the dev parts of stage 217 (three files over the cell): a vote of the
files weighted by the route instead of one file by the route.  No rule.

Every file gives its answer; the weight of a file is the posterior of its kind under the counted route (the scores
of the route divided by T, soft-max); the answer with the largest sum of weights wins (answers are compared as SQuAD
scores them).  T -> 0 is the route itself.  Dev parts only.

    python -I vote219.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.environ.get("MX_RESULTS") or os.path.join(HERE, "..")
sys.path.insert(0, R + "/stage217")
import route217 as W  # noqa: E402
from decide188 import pct, rows, scores_of  # noqa: E402

sys.path.insert(0, R + "/stage199")
from kinds199 import norm  # noqa: E402

z = np.load(R + "/stage217/data/questions.npz")
kind, role, uuid = z["kind"], z["role"], z["uuid"]
grams = W.Grams(z)
law = json.load(open(R + "/stage217/law.json"))["law"]
_, top, order, alpha = law.split(":")
top, order, alpha = int(top), int(order), float(alpha)
school = {k: np.flatnonzero((kind == k) & (role == "school")) for k in W.HOLD}
logp = []
for k in W.HOLD:
    c = np.bincount(grams.take(top, order, school[k][:W.SIGN])[0], minlength=W.BUCKETS).astype(np.float64)
    logp.append(np.log((c + alpha) / (c.sum() + alpha * W.BUCKETS)))


def scores(asked):
    f, o = grams.take(top, order, asked)
    return np.stack([np.bincount(o, weights=lp[f], minlength=len(asked)) for lp in logp], 1)


gold = json.load(open(R + "/stage175/data/gold.json"))
gold.update(json.load(open(R + "/stage188/data/gold.json")))
readers = ["blind", "nq-all", "hotpot-all"]
said = {w: {} for w in readers}
for w in readers:
    for t in ("alone", "o1", "o2"):
        for a in rows(R + "/stage210/data/answers/%s.%s.jsonl" % (w, t)):
            said[w][a["uuid"]] = a
conds = ("home",) + W.FIVE
part = sys.argv[1] if len(sys.argv) > 1 else "dev"
assert part == "dev"
print("T        " + "  ".join("%7s" % c for c in conds) + "   two with a skill   five")
for T in (0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 1e9):
    em = {}
    for c in conds:
        idx = np.flatnonzero((kind == c) & (role == part))
        s = scores(idx)
        if T == 0:
            w = np.zeros_like(s)
            w[np.arange(len(idx)), s.argmax(1)] = 1.0
        else:
            s = (s - s.max(1, keepdims=True)) / T
            w = np.exp(s)
            w /= w.sum(1, keepdims=True)
        right = []
        for i, u in enumerate(uuid[idx]):
            u = str(u)
            votes = {}
            for j, r in enumerate(readers):
                a = said[r][u]["answer"]
                key = norm(a)
                v = votes.setdefault(key, [0.0, a, -1.0])
                v[0] += w[i, j]
                if w[i, j] > v[2]:
                    v[1], v[2] = a, w[i, j]
            best = max(votes.values(), key=lambda v: v[0])
            right.append(scores_of(best[1], gold[u])[0])
        em[c] = pct(np.array(right))
    print("%-8s %s   %8.1f   %8.1f" % ("route" if T == 0 else "equal" if T > 1e8 else "%.0f" % T,
                                        "  ".join("%7.1f" % em[c] for c in conds), (em["nq"] + em["hotpot"]) / 2,
                                        float(np.mean([em[c] for c in W.FIVE]))))
