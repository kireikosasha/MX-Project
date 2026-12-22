"""Stage 133 (the notebook): a kept cell read on valid or on the standard test with a given folder of foreign tables and
a given folder of the memory of the corpus (the keep names both as they stood where the cell was taught; here they are
given).  The weights are those of the keep.

    python read133.py --enwik8 PATH/enwik8 --split test --cache CACHE --foreign TABLES/size-00900 --keep A.keep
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
    ap.add_argument("--cache", required=True, help="the folder of the memory of the corpus (prepare133.py)")
    ap.add_argument("--foreign", nargs="+", required=True, help="folders of foreign tables, read one after another")
    ap.add_argument("--keep", required=True)
    ap.add_argument("--mask", default="", help="places to leave out in a second number (a mask of long copies)")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    data = open(args.enwik8, "rb").read()
    k = torch.load(args.keep, weights_only=True, map_location="cpu")
    assert k.get("foreign"), "the cell was taught without a foreign memory"
    _, valid, test = cache.layout(data, k["test"])
    lo, hi = valid if args.split == "valid" else test
    text = cache.Text(data[lo:hi])
    model = foreign123.Reader(k["hidden"], closers=[p[1] for p in k["pairs"]], experts=foreign123.EXPERTS,
                              signals=foreign123.SIGNALS, size=k["size"], depth=k["depth"])
    model.load_state_dict(k["model"])
    model.to(args.device)
    model.eval()
    weights = sum(p.numel() for p in model.parameters())
    mask = torch.from_numpy(np.load(args.mask)) if args.mask else None
    for folder in args.foreign:
        memory = foreign123.Foreign(folder)
        lesson = foreign123.Lesson(text, foreign123.split_features(args.cache, args.split, k["pairs"], memory, text))
        del memory
        with torch.no_grad():
            r = foreign123.evaluate_stream(model, lesson, True)
        tail = "" if mask is None else ", without the long copies (%.2f %% of the places) %.4f" % (
            100 * mask.float().mean().item(), -r["ll"][~mask].mean().item() / math.log(2))
        lm.log("READ133 %s (%d weights) read with %s: %s %.4f%s" % (
            os.path.basename(args.keep), weights, os.path.basename(folder.rstrip("/")), args.split, r["bits"], tail))
        del lesson


if __name__ == "__main__":
    main()
