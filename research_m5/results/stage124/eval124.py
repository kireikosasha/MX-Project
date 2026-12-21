"""Stage 124: the bits of a kept cell of stage 116 (the control of stage 124: the same cell without the foreign memory)
on the test, with and without the places that stand in long verbatim copies in the foreign text (mask124.py).

    python eval124.py --enwik8 PATH/enwik8 --mask data/test-copies.npy --keep A.keep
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
        _, _, (lo, hi) = cache.layout(data, k["test"])
        assert len(mask) == hi - lo, "the mask is not of the test"
        closers = [p[1] for p in k["pairs"]]
        model = slow116.Reader(k["hidden"], closers=closers, experts=lm.EXPERTS, signals=lm.SIGNALS, slow=k["slow"],
                               size=k["size"])
        model.load_state_dict(k["model"])
        cache_dir = k["cache"] if os.path.isabs(k["cache"]) else os.path.join(HERE, k["cache"])
        lesson = slow116.Lesson(cache.Text(data[lo:hi]), slow116.split_features(cache_dir, "test", k["pairs"]))
        r = slow116.evaluate_stream(model, lesson, True)
        lm.log("EVAL124 %s test %.4f, without the long copies (%.2f %% of the test) %.4f" % (
            os.path.basename(path), r["bits"], 100 * mask.float().mean().item(),
            -r["ll"][~mask].mean().item() / math.log(2)))


if __name__ == "__main__":
    main()
