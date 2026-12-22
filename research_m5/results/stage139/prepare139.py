"""Stage 139: what the memory of enwik8 says on the valid and the test bytes of another text.

The text of text139.py has the first 90 MB of enwik8, so the memory of the corpus it is read with is the one already
counted (stage114/data/cache-standard).  Here that memory is not counted again: its tables are linked into a new
folder, and only the features of the new valid and test bytes are computed from them -- the lines of cache114.build
without the counting -- and then the first and the second guesses by the unchanged programs.

With --compare the new features are compared with those of the source: for enwik8 itself they must be the same.

    python prepare139.py --text data/facts8 --enwik8 PATH/enwik8 --source ../stage114/data/cache-standard \
        --pairs-from A.keep --cache data/cache-facts
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage114"))
import cache114 as cache  # noqa: E402
import second114  # noqa: E402
import tops114 as tops  # noqa: E402
from cache114 import lm  # noqa: E402

MB = 10 ** 6


def split_features(data, pairs, source, folder):
    """cache114.build for the valid and the test bytes, with the tables of the source."""
    t0 = time.time()
    _, valid, test = cache.layout(data, "standard")
    splits = {"valid": cache.Text(data[valid[0]:valid[1]]), "test": cache.Text(data[test[0]:test[1]])}
    feats = {name: cache.stack_features(s, pairs) for name, s in splits.items()}
    for k in list(dict.fromkeys(lm.GLOBAL + lm.LOCAL)):
        z = {name: lm.context_of(s, k) for name, s in splits.items()}
        if k in lm.GLOBAL:
            mem = cache.Memory.load(source, "order-%s" % k)
            for name, s in splits.items():
                feats[name].set_global(lm.GLOBAL.index(k), mem, z[name], s.x)
            del mem
        if k in lm.LOCAL:
            for name, s in splits.items():
                feats[name].set_local(lm.LOCAL.index(k), z[name], s)
        lm.log("  features: context %s done (%.0f s)" % (k, time.time() - t0))
    for name, f in feats.items():
        for a in cache.ARRAYS:
            np.save(os.path.join(folder, "%s.%s.npy" % (name, a)), getattr(f, a))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True)
    ap.add_argument("--enwik8", required=True)
    ap.add_argument("--source", required=True, help="the memory of enwik8 (stage114/data/cache-standard)")
    ap.add_argument("--pairs-from", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--compare", action="store_true")
    args = ap.parse_args()
    data = open(args.text, "rb").read()
    assert len(data) == 100 * MB, "the text must be 10^8 bytes"
    with open(args.enwik8, "rb") as fh:
        assert data[:90 * MB] == fh.read(90 * MB), "the first 90 MB of the text are not those of enwik8"
    pairs = [tuple(p) for p in torch.load(args.pairs_from, weights_only=True, map_location="cpu")["pairs"]]
    meta = json.load(open(os.path.join(args.source, "meta.json")))
    want = dict(version=cache.VERSION, test="standard", small=0.0, pairs=[list(p[:2]) for p in pairs],
                orders=[str(k) for k in lm.GLOBAL], local=[str(k) for k in lm.LOCAL])
    assert meta["want"] == want and meta["bytes"] == 90 * MB, "the source is not the memory of 90 MB with these pairs"
    folder = args.cache
    if not os.path.exists(os.path.join(folder, "meta.json")):
        os.makedirs(folder, exist_ok=True)
        for name in sorted(os.listdir(args.source)):
            if name.startswith("order-") and not os.path.lexists(os.path.join(folder, name)):
                os.symlink(os.path.abspath(os.path.join(args.source, name)), os.path.join(folder, name))
        split_features(data, pairs, args.source, folder)
        json.dump(dict(want=want, counts=meta["counts"], bytes=meta["bytes"], source=os.path.basename(args.source)),
                  open(os.path.join(folder, "meta.json"), "w"))
    tops.build(data, pairs, folder, "standard")
    second114.build(data, pairs, folder, "standard")
    if args.compare:
        same = True
        for name in cache.SPLITS:
            for a in cache.ARRAYS + ("gt", "lt", "g2"):
                mine = np.load(os.path.join(folder, "%s.%s.npy" % (name, a)))
                theirs = np.load(os.path.join(args.source, "%s.%s.npy" % (name, a)))
                if not np.array_equal(mine, theirs):
                    same = False
                    lm.log("  %s.%s differs from the source" % (name, a))
        lm.log("compare: the features are %s those of the source" % ("the same as" if same else "NOT"))
    lm.log("ready: %s" % folder)


if __name__ == "__main__":
    main()
