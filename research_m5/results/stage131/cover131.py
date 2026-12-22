"""Stage 131: how often a context of each length is met in the foreign memory of 900 MB and in the bigger one, at the
places of valid and of the test.  No cell is read: only the tables.  For every place the longest context met (none, 8,
12, 16, 24 or 32 bytes) is found in both memories, and the shares are printed side by side.

    python cover131.py --enwik8 PATH/enwik8 --old ../stage123/data/cache-foreign --big data/cache-foreign-big
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage123"))
sys.path.insert(0, os.path.join(HERE, "..", "stage120"))
sys.path.insert(0, os.path.join(HERE, "..", "stage116"))
sys.path.insert(0, os.path.join(HERE, "..", "stage114"))
import cache114 as cache  # noqa: E402
import foreign123  # noqa: E402
from cache114 import lm  # noqa: E402


def longest(folder, text):
    """The longest order met at every place (0 if none) and the count of the context of that order."""
    top = np.zeros(text.n, np.int32)
    for k in foreign123.ORDERS:
        total, _, _ = cache.Memory.load(folder, "order-%d" % k).look(lm.context_of(text, k))
        top[np.asarray(total) > 0] = k
    return top


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enwik8", required=True)
    ap.add_argument("--old", required=True)
    ap.add_argument("--big", required=True)
    args = ap.parse_args()
    data = open(args.enwik8, "rb").read()
    _, valid, test = cache.layout(data, "standard")
    for name, (lo, hi) in (("valid", valid), ("test", test)):
        text = cache.Text(data[lo:hi])
        old, big = longest(args.old, text), longest(args.big, text)
        lm.log("COVER131 %s: the longest foreign context met, share of places with 900 MB and with the bigger memory"
               % name)
        for k in (0,) + tuple(foreign123.ORDERS):
            lm.log("  %-5s %6.2f %%  %6.2f %%" % ("none" if k == 0 else k, 100 * (old == k).mean(),
                                                100 * (big == k).mean()))
        lm.log("  16 bytes or longer: %.2f %% and %.2f %%; longer with the bigger memory at %.2f %% of places" % (
            100 * (old >= 16).mean(), 100 * (big >= 16).mean(), 100 * (big > old).mean()))
        assert (big >= old).all(), "the bigger memory lost a context"


if __name__ == "__main__":
    main()
