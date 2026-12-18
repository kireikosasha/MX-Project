"""Stage 116: where115.py for several kept cells side by side (the cell of stage 115 or 116, with or without the
slow reader): bits a byte on valid by the place of the byte in its word, and the difference of each cell from the
first one, class by class.  No learning.

    python where116.py --enwik8 PATH --keep A.keep B.keep ...
"""
import argparse
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage115"))
sys.path.insert(0, os.path.join(HERE, "..", "stage114"))
import cache114 as cache  # noqa: E402
import dyneval115  # noqa: E402
import second114  # noqa: E402
import slow116  # noqa: E402
from cache114 import lm  # noqa: E402


def load(path):
    k = torch.load(path, weights_only=False)
    closers = [p[1] for p in k["pairs"]]
    if k.get("slow"):
        model = slow116.Reader(k["hidden"], closers=closers, experts=lm.EXPERTS, signals=lm.SIGNALS, slow=k["slow"],
                               size=k["size"])
    else:
        model = second114.Reader(k["hidden"], closers=closers, experts=lm.EXPERTS, signals=lm.SIGNALS)
    model.load_state_dict(k["model"])
    return model, k


def classes(text):
    x = np.frombuffer(text, np.uint8)
    w = ((x >= 48) & (x <= 57)) | ((x >= 65) & (x <= 90)) | ((x >= 97) & (x <= 122)) | (x >= 128)
    run = np.zeros(len(x), np.int64)
    for i in range(1, len(x)):
        run[i] = run[i - 1] + 1 if w[i - 1] else 0
    place = np.where(~w, 0, np.minimum(run + 1, 3))
    return place, ("outside a word", "first byte", "second byte", "third and later")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enwik8", required=True)
    ap.add_argument("--keep", nargs="+", required=True)
    ap.add_argument("--limit", type=int, default=0, help="a quick check: read only this many bytes")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    data = open(args.enwik8, "rb").read()
    rows = []
    for path in args.keep:
        model, k = load(path)
        _, (lo, hi), _ = cache.layout(data, k["test"])
        text = data[lo:hi]
        lesson = second114.Lesson(cache.Text(text), second114.split_features(k["cache"], "valid", k["pairs"]))
        bits = (-dyneval115.dynamic(model, lesson, "adam", 0.0, upto=args.limit or None) / math.log(2)).numpy()
        rows.append((os.path.basename(path).replace(".keep", ""), bits))
    n = len(rows[0][1])
    place, names = classes(data[lo:lo + n])
    first = rows[0][1]
    lm.log("WHERE116 valid %d bytes; bits a byte by class, and the change against %s" % (n, rows[0][0]))
    for name, bits in rows:
        lm.log("  %s: all %.4f (%+.2f %%)" % (name, bits.mean(), 100 * (bits.mean() / first.mean() - 1)))
        for c, cname in enumerate(names):
            m = place == c
            lm.log("    %-16s %5.1f %% of bytes  %.3f bits  %+.2f %%  (%+.2f %% of all bits of %s)" % (
                cname, 100 * m.mean(), bits[m].mean(), 100 * (bits[m].mean() / first[m].mean() - 1),
                100 * (bits[m].sum() - first[m].sum()) / first.sum(), rows[0][0]))


if __name__ == "__main__":
    main()
