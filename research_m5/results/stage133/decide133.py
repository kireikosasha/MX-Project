"""Stage 133: the rules of README, named before the cells were read.

  A. valid, dm-256 taught with 900 MB (stage 123, seed 0, 1.1439), read with the library of 8.12 GB.  The cell taught
     with that library reads 1.0854.  Knowledge is added without teaching again if the swapped cell takes at least
     half of that gain (1.1147 or less); in part if it is at least 1 % below 1.1439 (1.1325 or less); else it does not
     transfer.
  B. the standard test, the cell of stage 124 (33 epochs, 1.0926), read with the library of 8.12 GB: adds on the test
     if at least 2 % below 1.0926 (1.0707 or less); in part between 1 % and 2 %; else it does not.
"""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
TAUGHT, AGAIN, TEST = 1.1439, 1.0854, 1.0926


def lines(name):
    out = []
    for line in open(os.path.join(HERE, "logs", name)):
        m = re.search(r"SWAP133 (\S+) taught with (\S+), read with (\S+): (\w+) ([0-9.]+), without .*\) ([0-9.]+)", line)
        if m:
            out.append((m.group(1), m.group(2), m.group(3), m.group(4), float(m.group(5)), float(m.group(6))))
    return out


def main():
    back = lines("swap133-back.log")
    same = [r for r in back if r[0] == "enwik8__dev-dm-256-e11-foreign.keep"][0]
    assert abs(same[4] - TAUGHT) < 2e-4, "the cell of 900 MB is not read as it was"
    print("check: the cell taught with 900 MB, read with 900 MB: valid %.4f (was %.4f)" % (same[4], TAUGHT))
    for name, _, _, _, v, c in lines("swap133-valid.log"):
        print("%s read with the bigger library: valid %.4f, without the long copies %.4f" % (name, v, c))
        if name == "enwik8__dev-dm-256-e11-foreign.keep":
            share = (TAUGHT - v) / (TAUGHT - AGAIN)
            print("  %+.2f %% against 900 MB (%.4f); taught again: %.4f (%+.2f %%); the swap takes %.0f %% of that gain"
                  % (100 * (v / TAUGHT - 1), TAUGHT, AGAIN, 100 * (AGAIN / TAUGHT - 1), 100 * share))
            print("  A: %s" % ("knowledge is added without teaching again" if share >= 0.5 else
                               "in part" if v <= TAUGHT * 0.99 else "it does not transfer"))
    for name, _, _, _, v, c in back:
        if name != same[0]:
            print("back: %s (taught with the bigger library) read with 900 MB: valid %.4f, without the long copies "
                  "%.4f" % (name, v, c))
    for name, _, _, _, v, c in lines("swap133-test.log"):
        d = 100 * (v / TEST - 1)
        print("%s read with the bigger library: test %.4f (%+.2f %% against %.4f), without the long copies %.4f" % (
            name, v, d, TEST, c))
        print("  B: %s" % ("adds on the test without teaching again" if d <= -2 else "in part" if d <= -1 else
                           "it does not add"))


if __name__ == "__main__":
    main()
