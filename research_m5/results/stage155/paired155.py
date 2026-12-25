"""Stage 155, a look after the result (not a rule): paired differences of two devices on the same answers of the
test half (or the dev half: python paired155.py dev), with a bootstrap over subjects (the answers of one article go
together)."""
import json
import math
import os
import sys

import numpy as np

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
HALF, LN2 = math.log(0.5), math.log(2)
part = sys.argv[1] if len(sys.argv) > 1 else "test"
rows = [p for p in map(json.loads, open(R + "/stage145/data/school-probes.jsonl")) if p["split"] == "valid" and p["part"] == part]
pages = sorted({p["sub"] for p in rows})
index = {s: i for i, s in enumerate(pages)}
page = np.array([index[p["sub"]] for p in rows])
print("the %s half: %d answers of %d subjects" % (part, len(rows), len(pages)))
WHERE = {"whole-3": "stage151", "again-more": "stage151", "wide-more": "stage154", "whole-6": "stage155",
         "three": "stage155", "five": "stage155"}


def of(name):
    ll = np.load("%s/%s/data/ll/%s.squad-valid.npy" % (R, WHERE[name], name))
    written = np.array([bool((ll[p["at"]:p["at"] + p["length"]] > HALF).all()) for p in rows], dtype=np.float64)
    bits = np.array([-float(ll[p["at"]:p["at"] + p["length"]].astype(np.float64).sum()) / LN2 for p in rows])
    return written, bits


rng = np.random.default_rng(0)
members = [np.flatnonzero(page == i) for i in range(len(pages))]
draws = []
for _ in range(4000):
    pick = rng.integers(0, len(pages), len(pages))
    draws.append(np.concatenate([members[i] for i in pick]))
for a, b in (("whole-6", "whole-3"), ("five", "three"), ("five", "again-more"), ("five", "wide-more"),
             ("three", "wide-more"), ("wide-more", "again-more")):
    wa, ba = of(a)
    wb, bb = of(b)
    dw, db = 100 * (wa - wb), bb - ba
    sw = np.array([dw[d].mean() for d in draws])
    sb = np.array([db[d].mean() for d in draws])
    print("  %s against %s: written %+.2f points (95 %%: %+.2f .. %+.2f; above zero in %.1f %% of the draws), "
          "the answer cheaper by %+.4f bits (95 %%: %+.4f .. %+.4f; above zero in %.1f %%); written by both %d, "
          "only by the first %d, only by the second %d" % (
              a, b, dw.mean(), np.percentile(sw, 2.5), np.percentile(sw, 97.5), 100 * (sw > 0).mean(),
              db.mean(), np.percentile(sb, 2.5), np.percentile(sb, 97.5), 100 * (sb > 0).mean(),
              int((wa * wb).sum()), int((wa * (1 - wb)).sum()), int(((1 - wa) * wb).sum())))
