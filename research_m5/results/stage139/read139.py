"""Stage 139: kept cells read the text of the questions; the log-probability of every byte is saved.

read136.py with one change: what the cell gives to the true byte at every place of the split is written to a file
(natural logarithms), so that the answers can be scored one by one (score139.py).  The weights are those of the keep;
nothing is taught.

    python read139.py --text data/facts8 --split test --cache data/cache-facts --foreign data/tables/size-00900 \
        --out data/ll --keep A.keep B.keep
"""
import argparse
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
    ap.add_argument("--cache", required=True, help="the features of the text (prepare139.py)")
    ap.add_argument("--foreign", default="", help="the foreign tables, for the cells taught with a foreign memory")
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep", nargs="+", required=True)
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    os.makedirs(args.out, exist_ok=True)
    data = open(args.text, "rb").read()
    _, valid, test = cache.layout(data, "standard")
    lo, hi = valid if args.split == "valid" else test
    text = cache.Text(data[lo:hi])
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
            library = os.path.basename(args.foreign.rstrip("/"))
        else:
            model = slow116.Reader(k["hidden"], closers=closers, experts=lm.EXPERTS, signals=lm.SIGNALS, slow=k["slow"],
                                   size=k["size"])
            model.load_state_dict(k["model"])
            lesson = slow116.Lesson(text, slow116.split_features(args.cache, args.split, k["pairs"]))
            with torch.no_grad():
                r = slow116.evaluate_stream(model, lesson, True)
            library = "none"
        name = "%s__%s.%s.npy" % (os.path.basename(path)[:-len(".keep")], library, args.split)
        np.save(os.path.join(args.out, name), r["ll"].numpy().astype(np.float32))
        lm.log("READ139 %s (%d weights) library %s reads %s %s: %.4f bits a byte over all its bytes; saved %s" % (
            os.path.basename(path), sum(p.numel() for p in model.parameters()), library, os.path.basename(args.text),
            args.split, r["bits"], name))
        del lesson, model


if __name__ == "__main__":
    main()
