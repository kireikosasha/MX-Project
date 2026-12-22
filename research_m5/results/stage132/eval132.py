"""Stage 132: the bits of kept cells on the standard test, with and without the places of a mask of long copies.  A
cell with the foreign memory (rotate124.py) is read with the memory it was taught with; a cell without it as
eval124.py reads it.

    python eval132.py --enwik8 PATH/enwik8 --mask ../stage131/data/test-copies.npy --keep A.keep B.keep
"""
import argparse
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage123"))
sys.path.insert(0, os.path.join(HERE, "..", "stage120"))
sys.path.insert(0, os.path.join(HERE, "..", "stage116"))
sys.path.insert(0, os.path.join(HERE, "..", "stage114"))
import cache114 as cache  # noqa: E402
import foreign123  # noqa: E402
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
        stage = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(path))))  # STAGE/data/models/NAME.keep
        _, _, (lo, hi) = cache.layout(data, k["test"])
        assert len(mask) == hi - lo, "the mask is not of the test"
        closers = [p[1] for p in k["pairs"]]
        text = cache.Text(data[lo:hi])
        cache_dir = os.path.join(stage, k["cache"])
        if k.get("foreign"):
            model = foreign123.Reader(k["hidden"], closers=closers, experts=foreign123.EXPERTS,
                                      signals=foreign123.SIGNALS, size=k["size"], depth=k["depth"])
            memory = foreign123.Foreign(os.path.join(stage, k["foreign"]))
            lesson = foreign123.Lesson(text, foreign123.split_features(cache_dir, "test", k["pairs"], memory, text))
            evaluate = foreign123.evaluate_stream
            del memory
        else:
            model = slow116.Reader(k["hidden"], closers=closers, experts=lm.EXPERTS, signals=lm.SIGNALS,
                                   slow=k["slow"], size=k["size"])
            lesson = slow116.Lesson(text, slow116.split_features(cache_dir, "test", k["pairs"]))
            evaluate = slow116.evaluate_stream
        model.load_state_dict(k["model"])
        model.eval()
        with torch.no_grad():
            r = evaluate(model, lesson, True)
        lm.log("EVAL132 %s test %.4f, without the long copies (%.2f %% of the test) %.4f" % (
            os.path.basename(path), r["bits"], 100 * mask.float().mean().item(),
            -r["ll"][~mask].mean().item() / math.log(2)))


if __name__ == "__main__":
    main()
