"""Stage 124: the rules of README, named before the runs.

  A. The small cell with the encyclopedia (dm-256, 1.36 M weights) is better on the standard test than the best cell of
     the project without it (dm-2048 with the second layer of 512, 26.1 M weights, test 1.1395) if its test is below
     1.1395.  If its test is within 1 % of 1.1395 either way, the answer waits for a second seed (the mean of two).
  B. The gain holds on the test if the test of the cell with the encyclopedia is below that of the same cell without it
     (the control, 33 epochs, the same seed) by at least half the gain of stage 123 on valid (the mean of two seeds
     against 1.2531).
  C. If, without the places in long copies (mask124.py), the gain on the test is less than half the full gain, that is
     said as a caveat.
"""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
BIG = 1.1395  # stage 116, logs/enwik8__rotate116-bytes-s512-dm-2048-e33.log, 26 136 402 weights
BYTES_DEV = 1.2531  # stage 116, dm-256 bytes, mean of two seeds on valid
TXL, MOGRIFIER = 1.06, 1.146


def result(path):
    m = re.search(r"RESULT .* weights (\d+) valid ([0-9.]+) test ([0-9.]+)", open(path).read())
    return int(m.group(1)), float(m.group(2)), float(m.group(3))


def main():
    dev = []
    for tail in ("", "-seed1"):
        path = os.path.join(HERE, "..", "stage123", "logs", "dev", "enwik8__dev-dm-256-e11-foreign%s.log" % tail)
        dev.append(float(re.search(r"RESULT .* valid ([0-9.]+)", open(path).read()).group(1)))
    dev_gain = 1 - sum(dev) / len(dev) / BYTES_DEV
    w, fv, ft = result(os.path.join(HERE, "logs", "enwik8__rotate124-foreign-s256-depth2-dm-256-e33.log"))
    cw, cv, ct = result(os.path.join(HERE, "logs", "enwik8__control124-bytes-s256-dm-256-e33.log"))
    m = re.search(r"test without the long copies \((.*) of test\): ([0-9.]+) bits",
                  open(os.path.join(HERE, "logs", "enwik8__rotate124-foreign-s256-depth2-dm-256-e33.log")).read())
    share, fclean = m.group(1), float(m.group(2))
    cclean = float(re.search(r"EVAL124 .* without the long copies \(.*\) ([0-9.]+)",
                             open(os.path.join(HERE, "logs", "eval124.log")).read()).group(1))
    gain, clean_gain = 1 - ft / ct, 1 - fclean / cclean
    print("with the encyclopedia  weights %d  valid %.4f  test %.4f  without the long copies (%s) %.4f" % (
        w, fv, ft, share, fclean))
    print("control (without it)   weights %d  valid %.4f  test %.4f  without the long copies %.4f" % (cw, cv, ct, cclean))
    print("gain on the test %.2f %%, without the long copies %.2f %%; stage 123 on valid %.2f %%" % (
        100 * gain, 100 * clean_gain, 100 * dev_gain))
    print("against dm-2048 with the second layer (1.1395): %+.2f %%; Mogrifier LSTM (1.146) %+.2f %%; "
          "Transformer-XL 12 layers (1.06) %+.2f %%" % (100 * (ft / BIG - 1), 100 * (ft / MOGRIFIER - 1),
                                                       100 * (ft / TXL - 1)))
    if abs(ft / BIG - 1) < 0.01:
        print("A: within 1 % of 1.1395 -- waits for a second seed")
    else:
        print("A: %s" % ("the small cell with the encyclopedia is better" if ft < BIG else "not better"))
    print("B: %s" % ("the gain holds on the test" if gain >= dev_gain / 2 else "the gain does not hold"))
    if clean_gain < gain / 2:
        print("C: caveat -- without the long copies the gain is less than half")


if __name__ == "__main__":
    main()
