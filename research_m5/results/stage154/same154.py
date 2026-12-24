"""Stage 154: the kept states of plain text (enwik8, 24..32 MB) were removed after stage 151 and are made again by
stage144/states144.py as stage 144 made them.  Here the first reading of stage 151 is collected from the new states
as run151.sh collected it, and compared with what stage 151 kept (cache/plain.npz): the points that look, the run
of words each of them reads again, the scores, the log-probability of every byte.

    python same154.py --first whole-3.pt --counts C --states plain --cache stage151/data/cache/plain.npz --share 0.3
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for stage in ("stage148", "stage146", "stage144"):
    sys.path.insert(0, os.path.join(HERE, "..", stage))
import point146 as P  # noqa: E402
import point148  # noqa: E402
import states144  # noqa: E402


def gap(a, b):
    """The largest difference of two arrays where both are finite; they must be finite at the same places."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    fa, fb = np.isfinite(a), np.isfinite(b)
    if a.shape != b.shape or not (fa == fb).all():
        return float("inf")
    return float(np.abs(a[fa] - b[fa]).max()) if fa.any() else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--first", required=True)
    ap.add_argument("--counts", required=True)
    ap.add_argument("--states", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--share", type=float, default=0.3)
    ap.add_argument("--within", type=float, default=1e-3)
    args = ap.parse_args()
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    first, _ = P.head_of(args.first)
    points = states144.load(args.states)
    words = P.Words(points, P.counts_of(args.counts))
    old = point148.load(args.cache)
    new = point148.collect(first, points, words, float(old["tau"]), int(old["width"]), share=args.share)
    same = int(new["seen"]) == int(old["seen"]) and all(
        new[k].shape == old[k].shape and (new[k] == old[k]).all() for k in ("pts", "words", "idx", "there", "lead", "clen"))
    gaps = {k: gap(new[k], old[k]) for k in ("none", "s", "asked", "feats", "out")} if same else {}
    ok = same and max(gaps.values()) <= args.within
    print("SAME154 %s: %d points read, %d of them look (stage 151 kept %d and %d); the points, the runs and the "
          "candidates are %s; the largest difference: %s: %s" % (
              os.path.basename(args.states.rstrip("/")), int(new["seen"]), len(new["pts"]), int(old["seen"]),
              len(old["pts"]), "the same" if same else "NOT the same",
              ", ".join("%s %.2g" % kv for kv in gaps.items()) if gaps else "not compared",
              "the first reading is the same" if ok else "the first reading is NOT the same"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
