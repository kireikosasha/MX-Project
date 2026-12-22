"""Stage 135: the rules of README, named before the cells of stage 129 were there.

The kept cells of stage 129 (dm-128 and dm-64, taught with 900 MB, 33 epochs) read the standard test with 900 MB (the
number they left their run with) and with the library of 8.12 GB (stage 131), the weights unchanged.

  A. For each cell: it is at the level of Transformer-XL of 12 layers (41 M weights, 1.06) if the test with the bigger
     library is 1.06 or less; next to it if within 1 % above (1.0706 or less); else it is not.
  B. The gain of the swap is the same as for dm-256 (stage 133, -5.67 %) if it differs by less than 1 point; smaller or
     larger otherwise.
  C. A strict caveat if, without the places whose context of 64 bytes only the foreign text knows, the gain is less
     than half the full gain.
"""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
WIDE, SMALL, SWAP = 1.1395, 1.0306, -5.67  # dm-2048 without the library; dm-256 with 8.12 GB; its gain of the swap


def read(name):
    out = {}
    for line in open(os.path.join(HERE, "logs", name)):
        m = re.search(r"SWAP133 (\S+) taught with \S+, read with (\S+): test ([0-9.]+), without .*\) ([0-9.]+)", line)
        if m:
            out[m.group(1), m.group(2)] = float(m.group(3)), float(m.group(4))
    return out


def main():
    full, strict = read("swap135-test.log"), read("swap135-strict.log")
    for h in (128, 64):
        cell = "enwik8__rotate124-foreign-s%d-depth2-dm-%d-e33.keep" % (h, h)
        log = open(os.path.join(HERE, "..", "stage129", "logs", cell[:-5] + ".log")).read()
        m = re.search(r"RESULT .* weights (\d+) valid ([0-9.]+) test ([0-9.]+)", log)
        weights, was = int(m.group(1)), float(m.group(3))
        a, b = full[cell, "cache-foreign"][0], full[cell, "cache-foreign-big"][0]
        assert abs(a - was) < 2e-4, "the cell is not read as it left its run: %.4f and %.4f" % (a, was)
        gain = 100 * (b / a - 1)
        print("dm-%d (%d weights): the test %.4f with 900 MB, %.4f with 8.12 GB (%+.2f %%); without the long copies "
              "%.4f and %.4f" % (h, weights, a, b, gain, full[cell, "cache-foreign"][1],
                                 full[cell, "cache-foreign-big"][1]))
        print("  against dm-2048 without the library (%.4f, 26.1 M weights): %+.2f %%; against dm-256 with 8.12 GB "
              "(%.4f, 1.36 M weights): %+.2f %%" % (WIDE, 100 * (b / WIDE - 1), SMALL, 100 * (b / SMALL - 1)))
        print("  A: %s" % ("it is at the level of Transformer-XL of 12 layers (41 M weights, 1.06)" if b <= 1.06 else
                           "next to Transformer-XL of 12 layers (within 1 %)" if b <= 1.0706 else
                           "it is not at the level of Transformer-XL of 12 layers"))
        print("  B: the gain of the swap is %s (%+.2f %% for dm-256)" % (
            "the same as for dm-256" if abs(gain - SWAP) < 1 else "smaller" if gain > SWAP else "larger", SWAP))
        sa, sb = strict[cell, "cache-foreign"][1], strict[cell, "cache-foreign-big"][1]
        sgain = 100 * (sb / sa - 1)
        print("  without the places only the foreign text knows: %.4f and %.4f (%+.2f %%)%s" % (
            sa, sb, sgain, "" if sgain <= gain / 2 else " -- C: a strict caveat"))


if __name__ == "__main__":
    main()
