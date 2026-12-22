"""Stage 136: kept cells read on a text of 10^8 bytes laid out as enwik8 (valid 90..91 MB, test 95..100 MB) with a given
memory of that text and, for the cells taught with a foreign memory, a given folder of foreign tables.  The weights are
those of the keep; nothing is taught.

    python read136.py --text PATH/ruwik8 --split valid --cache data/cache-ru --foreign data/foreign-ru --keep A.keep B.keep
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
    ap.add_argument("--text", required=True)
    ap.add_argument("--split", choices=("valid", "test"), required=True)
    ap.add_argument("--cache", required=True, help="the memory of the text (prepare136.py)")
    ap.add_argument("--foreign", default="", help="the foreign tables of the text, for the cells taught with a foreign memory")
    ap.add_argument("--mask", default="", help="places to leave out in a second number (a mask of long copies)")
    ap.add_argument("--keep", nargs="+", required=True)
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    data = open(args.text, "rb").read()
    _, valid, test = cache.layout(data, "standard")
    lo, hi = valid if args.split == "valid" else test
    text = cache.Text(data[lo:hi])
    mask = torch.from_numpy(np.load(args.mask)) if args.mask else None
    memory = foreign123.Foreign(args.foreign) if args.foreign else None
    for path in args.keep:
        k = torch.load(path, weights_only=True, map_location="cpu")
        closers = [p[1] for p in k["pairs"]]
        if k.get("foreign"):
            assert memory is not None, "the cell was taught with a foreign memory: --foreign is needed"
            model = foreign123.Reader(k["hidden"], closers=closers, experts=foreign123.EXPERTS,
                                      signals=foreign123.SIGNALS, size=k["size"], depth=k["depth"])
            model.load_state_dict(k["model"])
            lesson = foreign123.Lesson(text, foreign123.split_features(args.cache, args.split, k["pairs"], memory, text))
            with torch.no_grad():
                r = foreign123.evaluate_stream(model, lesson, True)
            kind = "with the foreign memory %s" % os.path.basename(args.foreign.rstrip("/"))
        else:
            model = slow116.Reader(k["hidden"], closers=closers, experts=lm.EXPERTS, signals=lm.SIGNALS, slow=k["slow"],
                                   size=k["size"])
            model.load_state_dict(k["model"])
            lesson = slow116.Lesson(text, slow116.split_features(args.cache, args.split, k["pairs"]))
            with torch.no_grad():
                r = slow116.evaluate_stream(model, lesson, True)
            kind = "without a foreign memory"
        tail = "" if mask is None else ", without the long copies (%.2f %% of the places) %.4f" % (
            100 * mask.float().mean().item(), -r["ll"][~mask].mean().item() / math.log(2))
        lm.log("READ136 %s (%d weights) %s reads %s %s: %.4f%s" % (
            os.path.basename(path), sum(p.numel() for p in model.parameters()), kind, os.path.basename(args.text),
            args.split, r["bits"], tail))
        del lesson, model


if __name__ == "__main__":
    main()
