"""Stage 143: the rules of README from the readings of run143.sh.

    python decide143.py [--data data --logs logs]
"""
import argparse
import math
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LN2 = math.log(2)
NAME = "enwik8__rotate124-foreign-s256-depth2-dm-256-e33__cache-foreign-big"
SWAP, SWAP_CLEAN = 1.0306, 1.0338  # stage 133: the cell with the big library on the test, and without the long copies


def of_log(path):
    """The cell alone and with the pointer, as the reading printed them."""
    with open(path) as fh:
        m = re.search(r"reads \S+ (\w+): the cell ([0-9.]+) bits a byte, with the pointer ([0-9.]+)", fh.read())
    return m.group(1), float(m.group(2)), float(m.group(3))


def bits(ll, keep=None):
    ll = ll.astype(np.float64)
    return -(ll if keep is None else ll[keep]).mean() / LN2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "data"))
    ap.add_argument("--logs", default=os.path.join(HERE, "logs"))
    ap.add_argument("--copies", default=os.path.join(HERE, "..", "stage131", "data"))
    args = ap.parse_args()
    split, alone, both = of_log(os.path.join(args.logs, "read143-test.log"))
    assert split == "test"
    cell = np.load(os.path.join(args.data, "ll", NAME + ".test.npy"))
    with_p = np.load(os.path.join(args.data, "ll", NAME + "+pointer.test.npy"))
    assert abs(bits(cell) - alone) < 6e-5 and abs(bits(with_p) - both) < 6e-5
    print("check: the cell alone reads the test of enwik8 with the library of 8.12 GB at %.4f (stage 133: %.4f)" % (
        alone, SWAP))
    assert abs(alone - SWAP) < 6e-5, "the cell alone does not read what it read in stage 133"
    change = 100 * (bits(with_p) / bits(cell) - 1)
    word = ("the pointer adds up with the big library" if change <= -0.5 else
            "adds up in part" if change <= -0.1 else "does not add up")
    print("The rules of README (the cell of stage 124, the library of 8.12 GB, the pointer of stage 141)")
    print("  A: the test of enwik8: %.4f without the pointer, %.4f with it (%+.2f %%): %s" % (
        bits(cell), bits(with_p), change, word))
    mask = np.load(os.path.join(args.copies, "test-copies.npy")).astype(bool)
    assert len(mask) == len(cell)
    print("  B: without the long copies (%.2f %% of the places): %.4f without the pointer (stage 133: %.4f), %.4f "
          "with it (%+.2f %%)" % (100 * mask.mean(), bits(cell, ~mask), SWAP_CLEAN, bits(with_p, ~mask),
                                  100 * (bits(with_p, ~mask) / bits(cell, ~mask) - 1)))
    path = os.path.join(args.logs, "read143-valid.log")
    if os.path.exists(path):
        split, a, b = of_log(path)
        assert split == "valid"
        print("  B: the valid of enwik8: %.4f without the pointer, %.4f with it (%+.2f %%)" % (a, b, 100 * (b / a - 1)))
    path = os.path.join(args.logs, "read143-test-school.log")
    if os.path.exists(path):
        split, a, b = of_log(path)
        assert split == "test" and abs(a - alone) < 6e-5
        print("  B: the test of enwik8 with the pointer of the school (stage 142): %.4f (%+.2f %%)" % (
            b, 100 * (b / a - 1)))


if __name__ == "__main__":
    main()
