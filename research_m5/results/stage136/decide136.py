"""Stage 136: the rules of README, named before the runs.

Cells (dm-256, 11 epochs, seed 0, the debug runs of stages 116 and 123): taught on enwik8 with the foreign memory of
enwik9 (E) and without one (E0); taught on ruwik8 with the foreign memory of ruwik9 (R) and without one (R0).  Every
cell reads the valid text of each language with the memory of that language; nothing is taught for a reading.

  A. On the Russian valid: the skill of the reader carries over if E is within 3 % of R; carries over in part if it is
     further but E is below R0 (a reader taught on another language, with the library, beats a native reader without
     it); does not carry over if E is not below R0.
  B. The library for a foreign-taught reader: works if its gain for the foreign-taught reader (E against E0 on the
     Russian valid) is at least half its gain for the native one (R against R0); else it works less than half as well.
  C. Back, on the English valid: the same as A with the languages exchanged (R against E, and against E0).
  D. A caveat to A if, without the long copies of the Russian valid, the answer of A is another.
"""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
E, E1, E33, E64, E0 = ("enwik8__dev-dm-256-e11-foreign.keep", "enwik8__dev-dm-256-e11-foreign-seed1.keep",
                       "enwik8__rotate124-foreign-s256-depth2-dm-256-e33.keep", "enwik8__dev-dm-64-e11-foreign.keep",
                       "enwik8__dev-dm-256-e11-bytes.keep")
R, R0 = "ruwik8__dev-dm-256-e11-foreign.keep", "ruwik8__dev-dm-256-e11-bytes.keep"


def read(name):
    out = {}
    for line in open(os.path.join(HERE, "logs", name)):
        m = re.search(r"READ136 (\S+) \((\d+) weights\) .* reads \S+ \S+: ([0-9.]+), without the long copies "
                      r"\(([0-9.]+) % of the places\) ([0-9.]+)", line)
        if m:
            out[m.group(1)] = float(m.group(3)), float(m.group(5)), float(m.group(4)), int(m.group(2))
    return out


def taught(name):
    log = open(os.path.join(HERE, "logs", name[:-5] + ".log")).read()
    return float(re.search(r"RESULT .* valid ([0-9.]+)", log).group(1))


def answer(foreign, native, bare):
    gap = 100 * (foreign / native - 1)
    if gap <= 3:
        return gap, "the skill of the reader carries over"
    if foreign < bare:
        return gap, "the skill of the reader carries over in part"
    return gap, "the skill of the reader does not carry over"


def main():
    ru = read("read136-ru-valid.log")
    ru.update(read("read136-ru-native-valid.log"))
    en = read("read136-en-valid.log")
    rt = read("read136-ru-test.log")
    rt.update(read("read136-ru-native-test.log"))
    assert abs(en[E][0] - 1.1439) < 2e-4, "the English cell is not read as it left its run: %.4f" % en[E][0]
    for cell in (R, R0):
        assert abs(ru[cell][0] - taught(cell)) < 2e-4, "%s is not read as it left its run" % cell
    print("the Russian valid (%.2f %% of it in long copies), dm-256, 11 epochs, seed 0:" % ru[E][2])
    for name, cell in (("taught on English, with the library (E)", E), ("  the same, seed 1", E1),
                       ("  the same, 33 epochs (stage 124)", E33), ("  dm-64 (stage 125)", E64),
                       ("taught on English, no library (E0)", E0), ("taught on Russian, with the library (R)", R),
                       ("taught on Russian, no library (R0)", R0)):
        print("  %-42s valid %.4f, without the long copies %.4f; test %.4f" % (name, ru[cell][0], ru[cell][1], rt[cell][0]))
    gap, a = answer(ru[E][0], ru[R][0], ru[R0][0])
    print("  A: %s (E is %+.2f %% from R; R0 is %+.2f %% from R)" % (a, gap, 100 * (ru[R0][0] / ru[R][0] - 1)))
    gap1, a1 = answer(ru[E1][0], ru[R][0], ru[R0][0])
    print("     seed 1 of E: %+.2f %% from R, %s" % (gap1, "the same answer" if a1 == a else "another answer: " + a1))
    ge, gr = 100 * (1 - ru[E][0] / ru[E0][0]), 100 * (1 - ru[R][0] / ru[R0][0])
    print("  B: the library %s for the foreign-taught reader (its gain %.2f %%; for the native reader %.2f %%)" % (
        "works" if ge >= gr / 2 else "works less than half as well", ge, gr))
    gapc, ac = answer(ru[E][1], ru[R][1], ru[R0][1])
    print("  D: without the long copies E is %+.2f %% from R%s" % (
        gapc, "" if ac == a else " -- a caveat: there the answer is: " + ac))
    print("the English valid:")
    for name, cell in (("taught on English, with the library (E)", E), ("taught on English, no library (E0)", E0),
                       ("taught on Russian, with the library (R)", R), ("taught on Russian, no library (R0)", R0)):
        print("  %-42s valid %.4f, without the long copies %.4f" % (name, en[cell][0], en[cell][1]))
    gap, c = answer(en[R][0], en[E][0], en[E0][0])
    print("  C: back, %s (R is %+.2f %% from E; E0 is %+.2f %% from E)" % (c, gap, 100 * (en[E0][0] / en[E][0] - 1)))


if __name__ == "__main__":
    main()
