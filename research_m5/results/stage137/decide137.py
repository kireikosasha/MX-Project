"""Stage 137: the rules of README, named before the run and before stage 136 gave its first number.

M is one dm-256 reader (1.36 M weights) taught on enwik8 and ruwik8 in turn, 22 epochs: each text is read once, as
the native cells read theirs (E of stage 123 on enwik8, R of stage 136 on ruwik8; 11 epochs each, seed 0).  Every
cell reads the valid text of a language with the memory and the foreign tables of that language.

  A. The price of the second language is the mean of two losses: M against E on the English valid and M against R on
     the Russian valid, in per cent of the bits.  Up to 0.97 % (the spread of two seeds of dm-256): the second
     language costs the reader nothing.  Up to 1.66 % (what halving the weights costs: dm-128 against dm-256 on the
     English valid, stage 125): one reader for two languages is better than two readers of half the weights.
     Above: two readers of half the weights are better.
  B. For reading: the two losses apart.
  C. A caveat to A if, without the long copies of the valid texts, the answer of A is another.
  D. For reading: M next to the readers of stage 136 that were not taught the language they read.
"""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
S136 = os.path.join(HERE, "..", "stage136", "logs")
M = "mix__dev-dm-256-e22-foreign.keep"
E, R = "enwik8__dev-dm-256-e11-foreign.keep", "ruwik8__dev-dm-256-e11-foreign.keep"
SEEDS, HALF = 0.97, 1.66


def read(path):
    out = {}
    for line in open(path):
        m = re.search(r"READ136 (\S+) \((\d+) weights\) .* reads \S+ \S+: ([0-9.]+), without the long copies "
                      r"\(([0-9.]+) % of the places\) ([0-9.]+)", line)
        if m:
            out[m.group(1)] = float(m.group(3)), float(m.group(5)), int(m.group(2))
    return out


def answer(price):
    if price <= SEEDS:
        return "the second language costs the reader nothing (within the spread of seeds)"
    if price <= HALF:
        return "one reader for two languages is better than two readers of half the weights"
    return "two readers of half the weights are better than one reader for two languages"


def main():
    en = read(os.path.join(HERE, "logs", "read137-en-valid.log"))
    ru = read(os.path.join(HERE, "logs", "read137-ru-valid.log"))
    rt = read(os.path.join(HERE, "logs", "read137-ru-test.log"))
    log = open(os.path.join(HERE, "logs", M[:-5] + ".log")).read()
    left = re.search(r"RESULT mix137 .* valid ([0-9.]+) and ([0-9.]+)", log)
    assert abs(en[M][0] - float(left.group(1))) < 2e-4 and abs(ru[M][0] - float(left.group(2))) < 2e-4, (
        "the mixed cell is not read as it left its run")
    assert abs(en[E][0] - 1.1439) < 2e-4, "the English cell is not read as it left its run: %.4f" % en[E][0]
    native = float(re.search(r"RESULT .* valid ([0-9.]+)", open(os.path.join(S136, R[:-5] + ".log")).read()).group(1))
    assert abs(ru[R][0] - native) < 2e-4, "the Russian cell is not read as it left its run: %.4f" % ru[R][0]
    assert en[M][2] == en[E][2] == ru[R][2], "the cells are not of one size"
    print("dm-256, %d weights; M is taught on both texts in turn (22 epochs), E and R on one (11 epochs):" % en[M][2])
    print("  the English valid: M %.4f, E %.4f; without the long copies %.4f and %.4f" % (
        en[M][0], en[E][0], en[M][1], en[E][1]))
    print("  the Russian valid: M %.4f, R %.4f; without the long copies %.4f and %.4f; the test %.4f and %.4f" % (
        ru[M][0], ru[R][0], ru[M][1], ru[R][1], rt[M][0], rt[R][0]))
    le, lr = 100 * (en[M][0] / en[E][0] - 1), 100 * (ru[M][0] / ru[R][0] - 1)
    a = answer((le + lr) / 2)
    print("  A: %s (the price is %+.2f %%)" % (a, (le + lr) / 2))
    print("  B: on English M is %+.2f %% from the native reader, on Russian %+.2f %%" % (le, lr))
    ce, cr = 100 * (en[M][1] / en[E][1] - 1), 100 * (ru[M][1] / ru[R][1] - 1)
    c = answer((ce + cr) / 2)
    print("  C: without the long copies the price is %+.2f %%%s" % (
        (ce + cr) / 2, "" if c == a else " -- a caveat: there the answer is: " + c))
    there = read(os.path.join(S136, "read136-ru-valid.log"))
    back = read(os.path.join(S136, "read136-en-valid.log"))
    print("  D: the Russian valid by the reader taught only on English %.4f (%+.2f %% from R); the English valid by "
          "the reader taught only on Russian %.4f (%+.2f %% from E)" % (
              there[E][0], 100 * (there[E][0] / ru[R][0] - 1), back[R][0], 100 * (back[R][0] / en[E][0] - 1)))


if __name__ == "__main__":
    main()
