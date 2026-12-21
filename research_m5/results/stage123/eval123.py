"""Stage 123: the bits of the kept cells of stage 116 (the comparison of stage 123) on valid, with and without the places
that stand in long verbatim copies in the foreign text (mask123.py).

    python eval123.py --enwik8 PATH/enwik8 --mask data/valid-copies.npy --keep A.keep B.keep
"""
import argparse
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage116"))
sys.path.insert(0, os.path.join(HERE, "..", "stage114"))
import cache114 as cache  # noqa: E402
import slow116  # noqa: E402
from cache114 import lm  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enwik8", required=True)
    ap.add_argument("--mask", required=True)
    ap.add_argument("--keep", nargs="+", required=True)
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    data = open(args.enwik8, "rb").read()
    mask = torch.from_numpy(np.load(args.mask))
    for path in args.keep:
        k = torch.load(path, weights_only=False)
        _, (lo, hi), _ = cache.layout(data, k["test"])
        closers = [p[1] for p in k["pairs"]]
        model = slow116.Reader(k["hidden"], closers=closers, experts=lm.EXPERTS, signals=lm.SIGNALS, slow=k["slow"],
                               size=k["size"])
        model.load_state_dict(k["model"])
        cache_dir = os.path.join(HERE, "..", "stage116", k["cache"])
        lesson = slow116.Lesson(cache.Text(data[lo:hi]), slow116.split_features(cache_dir, "valid", k["pairs"]))
        r = slow116.evaluate_stream(model, lesson, True)
        lm.log("EVAL123 %s valid %.4f, without the long copies (%.2f %% of valid) %.4f" % (
            os.path.basename(path), r["bits"], 100 * mask.float().mean().item(),
            -r["ll"][~mask].mean().item() / math.log(2)))


if __name__ == "__main__":
    main()
