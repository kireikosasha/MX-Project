"""Stage 136: the memory of another text of 10^8 bytes, laid out as enwik8 is (0..90 MB the text the memory is counted
over, 90..91 MB valid, 95..100 MB test), with the bracket pairs of a kept cell -- so that the cell can read the text.
Counted by the programs the taught runs use when they start (the memory, the first guesses, the second guesses).

    python prepare136.py --text PATH/ruwik8 --pairs-from A.keep --cache data/cache-ru
"""
import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage114"))
import cache114 as cache  # noqa: E402
import second114  # noqa: E402
import tops114 as tops  # noqa: E402
from cache114 import lm  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True)
    ap.add_argument("--pairs-from", required=True)
    ap.add_argument("--cache", required=True)
    args = ap.parse_args()
    data = open(args.text, "rb").read()
    assert len(data) == 10 ** 8, "the text must be 10^8 bytes"
    pairs = [tuple(p) for p in torch.load(args.pairs_from, weights_only=True, map_location="cpu")["pairs"]]
    lm.log("the pairs the text itself gives (its first 8 MB), for the record:")
    lm.laws.find_stack(cache.Text(data[:8 * cache.MB], first_source=0).documents(), log=lm.log)
    lm.log("the pairs of the kept cell, used here: " + ", ".join("%r %r" % (bytes([p[0]]), bytes([p[1]])) for p in pairs))
    cache.build(data, pairs, args.cache, "standard")
    tops.build(data, pairs, args.cache, "standard")
    second114.build(data, pairs, args.cache, "standard")
    lm.log("ready: %s" % args.cache)


if __name__ == "__main__":
    main()
