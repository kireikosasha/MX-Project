"""Stage 134: the rules of README, named before the cells were read with the tables of build134.py.

The cell of stage 124 (taught with 900 MB, 33 epochs) reads the standard test with the foreign memory cut at several
sizes; the debug cells read valid.  The program is checked first: at 900 MB the test must read 1.0926 and valid (the
debug dm-256 of stage 123) 1.1439; at the whole text 1.0306 and 1.0857 (stage 133).

  A. Two triplings on the test, 0.9 -> 2.7 GB and 2.7 GB -> the whole text (8.12 GB), in per cent of the bits: it does
     not saturate if the second gives at least two thirds of the first; it slows down between one third and two
     thirds; it saturates below one third.
"""
import glob
import math
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
MB = 10 ** 6
KNOWN = {"test": (1.0926, 1.0306), "valid": (1.1439, 1.0857)}  # at 900 MB and at the whole text
CELLS = {"test": "enwik8__rotate124-foreign-s256-depth2-dm-256-e33.keep", "valid": "enwik8__dev-dm-256-e11-foreign.keep"}


def read(name):
    out = {}
    for line in open(os.path.join(HERE, "logs", name)):
        m = re.search(r"SWAP133 (\S+) taught with \S+, read with (size-\d+): \w+ ([0-9.]+), without .*\) ([0-9.]+)", line)
        if m:
            out[m.group(1), m.group(2)] = float(m.group(3)), float(m.group(4))
    return out


def main():
    sizes = {}  # from the logs of build134.py: the tables themselves are removed after the readings
    for path in sorted(glob.glob(os.path.join(HERE, "logs", "build134-*.log"))):
        for line in open(path):
            m = re.search(r"build134 (size-\d+) saved: (\d+) bytes of foreign text read", line)
            if m:
                assert sizes.setdefault(m.group(1), int(m.group(2))) == int(m.group(2)), line
    names = sorted(sizes, key=sizes.get)
    # the snapshots are cut at the ends of the pieces, so "900 MB" holds 899.88 MB: the nearest one is taken
    at900 = min(names, key=lambda n: abs(sizes[n] - 900 * MB))
    assert abs(sizes[at900] - 900 * MB) < MB, sizes[at900]
    whole = names[-1]
    mid = min(names, key=lambda n: abs(sizes[n] - 2700 * MB))
    for split in ("test", "valid"):
        r = read("swap134-%s.log" % split)
        cell = CELLS[split]
        a, b = r[cell, at900][0], r[cell, whole][0]
        assert abs(a - KNOWN[split][0]) < 2e-4 and abs(b - KNOWN[split][1]) < 2e-4, (split, a, b)
        print("check, %s: %.4f at 900 MB and %.4f at the whole text, as stages 124, 123 and 133 read them" % (split, a, b))
        for c in sorted({k[0] for k in r}):
            print("%s, %s:" % (split, c))
            prev = None
            for n in names:
                if (c, n) not in r:
                    continue
                v, clean = r[c, n]
                step = "" if prev is None else "  %+.2f %% for x%.2f of text" % (100 * (v / prev[1] - 1),
                                                                                sizes[n] / prev[0])
                print("  %8.1f MB  %.4f (without the long copies %.4f)  %+.2f %% against 900 MB%s" % (
                    sizes[n] / MB, v, clean, 100 * (v / r[c, at900][0] - 1), step))
                prev = sizes[n], v
    r = read("swap134-test.log")
    cell = CELLS["test"]
    a, m, w = r[cell, at900][0], r[cell, mid][0], r[cell, whole][0]
    first, second = 100 * (1 - m / a), 100 * (1 - w / m)
    ratio = second / first
    print("the test: %.4f at %.2f GB, %.4f at %.2f GB, %.4f at %.2f GB" % (
        a, sizes[at900] / 1e9, m, sizes[mid] / 1e9, w, sizes[whole] / 1e9))
    print("  the first tripling (x%.2f) takes %.2f %%, the second (x%.2f) %.2f %%: the second is %.2f of the first" % (
        sizes[mid] / sizes[at900], first, sizes[whole] / sizes[mid], second, ratio))
    print("  A: %s" % ("it does not saturate" if ratio >= 2 / 3 else "it slows down" if ratio >= 1 / 3 else
                       "it saturates"))
    slope = math.log(w / m) / math.log(sizes[whole] / sizes[mid])
    need = sizes[whole] * (0.99 / w) ** (1 / slope)
    print("  for reading only: with the slope of the second tripling, 0.99 (Transformer-XL of 24 layers, 277 M "
          "weights) would take %.0f GB of text, %.1f times what there is -- a line drawn beyond the measured" % (
              need / 1e9, need / sizes[whole]))


if __name__ == "__main__":
    main()
