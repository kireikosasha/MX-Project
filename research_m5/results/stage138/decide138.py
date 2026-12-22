"""Stage 138: the rules of README, named before the run.

The cell of stage 124 (taught with 900 MB, 33 epochs) reads the standard test with 900 MB of foreign text taken out of
the same 8.12 GB in four ways: the oldest pages (the library of stage 123), the pages a search finds first, pages at
random, the youngest pages.  The program is checked first: the oldest 90 MB counted by order138.py must read the test
as stage 134 read it (1.1608), the oldest 900 MB 1.0926, the whole text 1.0306.

  A. What the search is worth, at 900 MB on the test: the share f of the way from the random pages to the whole text
     that the found pages go, f = (random - found) / (random - whole).  The search stands in for most of the counting
     if f is at least 0.5; for a part of it from 0.2; it does not stand in for the counting below 0.2.
  B. For reading: every order at 90, 270 and 900 MB next to the order of stage 134 (the oldest first), and the size
     of text in that order that reads the same.
  C. A caveat to A if, without the places a query has seen and the long copies, the answer of A is another.
  D. For reading: f on valid for the debug cells dm-256 and dm-64.
"""
import math
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
TEST = "enwik8__rotate124-foreign-s256-depth2-dm-256-e33.keep"
VALID = ("enwik8__dev-dm-256-e11-foreign.keep", "enwik8__dev-dm-64-e11-foreign.keep")


def read(name, split):
    out = {}
    path = os.path.join(HERE, "logs", "parts", "%s-%s.log" % (name, split))
    for line in open(path):
        m = re.search(r"SWAP133 (\S+) taught .*: \w+ ([0-9.]+), without the long copies \(([0-9.]+) % of the places\) "
                      r"([0-9.]+)", line)
        if m:
            out[m.group(1)] = float(m.group(2)), float(m.group(4)), float(m.group(3))
    return out


def curve134():
    """(MB, bits) of the test in the order of stage 134."""
    text = open(os.path.join(HERE, "..", "stage134", "logs", "decision.txt")).read()
    part = text[text.index("test, " + TEST):text.index("check, valid")]
    return [(float(a), float(b)) for a, b in re.findall(r"^\s+([0-9.]+) MB\s+([0-9.]+) \(", part, re.M)]


def same_size(curve, bits):
    """MB of text in the order of stage 134 that reads the test at these bits (between the points, on a log-log line)."""
    if bits > curve[0][1]:
        return "less than %.0f MB" % curve[0][0]
    if bits < curve[-1][1]:
        return "more than %.0f MB" % curve[-1][0]
    for (s0, b0), (s1, b1) in zip(curve, curve[1:]):
        if b1 <= bits <= b0:
            t = (math.log(b0) - math.log(bits)) / (math.log(b0) - math.log(b1))
            return "%.0f MB" % math.exp(math.log(s0) + t * (math.log(s1) - math.log(s0)))


def answer(f):
    if f >= 0.5:
        return "the search stands in for most of the counting"
    if f >= 0.2:
        return "the search stands in for a part of the counting"
    return "the search does not stand in for the counting"


def main():
    curve = curve134()
    at = dict((round(s), b) for s, b in curve)
    whole, old = read("all", "test")[TEST], read("oldest-size-00900", "test")[TEST]
    check = read("oldest-size-00090", "test")[TEST]
    assert abs(check[0] - at[90]) < 5e-4, "the oldest 90 MB read %.4f, stage 134 read %.4f" % (check[0], at[90])
    assert abs(old[0] - 1.0926) < 2e-4 and abs(whole[0] - 1.0306) < 2e-4, (old[0], whole[0])
    print("check: the oldest 90 MB counted by order138.py read the test at %.4f (stage 134: %.4f); the oldest 900 MB "
          "%.4f, the whole text %.4f" % (check[0], at[90], old[0], whole[0]))
    print("the standard test, dm-256 of stage 124; in brackets without the %.2f %% of places that a query has seen or "
          "that stand in long copies:" % whole[2])
    got = {}
    for name in ("search", "random", "youngest"):
        for size in (90, 270, 900):
            path = "%s-size-%05d" % (name, size)
            if not os.path.exists(os.path.join(HERE, "logs", "parts", path + "-test.log")):
                continue
            r = read(path, "test")[TEST]
            got[name, size] = r
            print("  %-8s %4d MB  %.4f (%.4f)  %+.2f %% against the oldest %d MB (%.4f); reads as %s of the oldest" % (
                name, size, r[0], r[1], 100 * (r[0] / at[size] - 1), size, at[size], same_size(curve, r[0])))
    print("  the oldest 900 MB %.4f (%.4f), the whole 8.12 GB %.4f (%.4f)" % (old[0], old[1], whole[0], whole[1]))
    s, r = got["search", 900], got["random", 900]
    f = (r[0] - s[0]) / (r[0] - whole[0])
    a = answer(f)
    print("  A: %s (f = %.2f: random %.4f, found %.4f, whole %.4f)" % (a, f, r[0], s[0], whole[0]))
    print("  B: at 900 MB the found pages are %+.2f %% from the random ones, %+.2f %% from the oldest, the youngest "
          "%+.2f %% from the oldest" % (100 * (s[0] / r[0] - 1), 100 * (s[0] / old[0] - 1),
                                        100 * (got["youngest", 900][0] / old[0] - 1)))
    fc = (r[1] - s[1]) / (r[1] - whole[1])
    c = answer(fc)
    print("  C: without the places a query has seen and the long copies f = %.2f%s" % (
        fc, "" if c == a else " -- a caveat: there the answer is: " + c))
    for cell in VALID:
        w = read("all", "valid")[cell]
        s, r = read("search-size-00900", "valid")[cell], read("random-size-00900", "valid")[cell]
        print("  D: valid, %s: random %.4f, found %.4f, whole %.4f: f = %.2f (without the seen places and the long "
              "copies %.2f)" % (cell, r[0], s[0], w[0], (r[0] - s[0]) / (r[0] - w[0]), (r[1] - s[1]) / (r[1] - w[1])))


if __name__ == "__main__":
    main()
