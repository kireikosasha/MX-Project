"""Stage 133: the library grows, the reader is not taught again.  A kept cell that was taught with one foreign memory
is read with another one: the weights are those of the keep, only the folder of the tables is changed.  The bits on
valid or on the standard test, with and without the places of a mask of long copies.

    python swap133.py --enwik8 PATH/enwik8 --split valid --mask ../stage131/data/valid-copies.npy \
        --foreign ../stage131/data/cache-foreign-big --keep A.keep B.keep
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
from cache114 import lm  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enwik8", required=True)
    ap.add_argument("--split", choices=("valid", "test"), required=True)
    ap.add_argument("--mask", required=True)
    ap.add_argument("--foreign", required=True, help="the folder of the tables the cell is read with")
    ap.add_argument("--keep", nargs="+", required=True)
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    data = open(args.enwik8, "rb").read()
    mask = torch.from_numpy(np.load(args.mask))
    memory = foreign123.Foreign(args.foreign)
    for path in args.keep:
        k = torch.load(path, weights_only=False)
        assert k.get("foreign"), "the cell was taught without a foreign memory"
        stage = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(path))))  # STAGE/data/models/NAME.keep
        _, valid, test = cache.layout(data, k["test"])
        lo, hi = valid if args.split == "valid" else test
        assert len(mask) == hi - lo, "the mask is not of this split"
        closers = [p[1] for p in k["pairs"]]
        text = cache.Text(data[lo:hi])
        model = foreign123.Reader(k["hidden"], closers=closers, experts=foreign123.EXPERTS,
                                  signals=foreign123.SIGNALS, size=k["size"], depth=k["depth"])
        lesson = foreign123.Lesson(text, foreign123.split_features(os.path.join(stage, k["cache"]), args.split,
                                                                   k["pairs"], memory, text))
        model.load_state_dict(k["model"])
        model.eval()
        with torch.no_grad():
            r = foreign123.evaluate_stream(model, lesson, True)
        lm.log("SWAP133 %s taught with %s, read with %s: %s %.4f, without the long copies (%.2f %% of the places) %.4f"
               % (os.path.basename(path), os.path.basename(k["foreign"]), os.path.basename(args.foreign.rstrip("/")),
                  args.split, r["bits"], 100 * mask.float().mean().item(),
                  -r["ll"][~mask].mean().item() / math.log(2)))
        del lesson


if __name__ == "__main__":
    main()
