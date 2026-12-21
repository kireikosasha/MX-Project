"""Stage 129: the rules of README, named before the runs.

  A. For dm-128 and for dm-64 apart: the narrow reader with the encyclopedia is better on the standard test than the
     best cell of the project without it (dm-2048 with the second layer of 512, 26.1 M weights, test 1.1395) if its test
     is below 1.1395.  If its test is within 1 % of 1.1395 either way, the answer waits for a second seed.
  B. The price of the narrow reader: how much higher its test is than that of dm-256 with the encyclopedia (stage 124,
     1.0926).  It grows with the three passes if it is higher on the test than on the debug runs of valid (stage 125
     against stage 123, seed 0: 1.1439) by at least 1 point; it falls if lower by at least 1 point; else the same.
  C. If the test without the places in long copies (mask124.py) is not below 1.1395 while the full test is, that is
     said as a caveat to A.
"""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
BIG = 1.1395  # stage 116, logs/enwik8__rotate116-bytes-s512-dm-2048-e33.log, 26 136 402 weights
BIG_WEIGHTS = 26136402
MID = 1.0926  # stage 124, dm-256 with the encyclopedia, seed 0, 33 epochs
MID_DEV = 1.1439  # stage 123, dm-256 with the encyclopedia, seed 0, 11 epochs, valid
TXL, MOGRIFIER = 1.06, 1.146


def result(path):
    text = open(path).read()
    m = re.search(r"RESULT .* weights (\d+) valid ([0-9.]+) test ([0-9.]+) minutes ([0-9.]+)", text)
    c = re.search(r"test without the long copies \((.*) of test\): ([0-9.]+) bits", text)
    return int(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4)), c.group(1), float(c.group(2))


def dev(h):
    path = os.path.join(HERE, "..", "stage125", "logs", "enwik8__dev-dm-%d-e11-foreign.log" % h)
    return float(re.search(r"RESULT .* valid ([0-9.]+)", open(path).read()).group(1))


def main():
    for h in (128, 64):
        w, v, t, minutes, share, clean = result(os.path.join(
            HERE, "logs", "enwik8__rotate124-foreign-s%d-depth2-dm-%d-e33.log" % (h, h)))
        d = dev(h)
        price, price_dev = t / MID - 1, d / MID_DEV - 1
        print("dm-%d with the encyclopedia  weights %d (%.1f times fewer than dm-2048)  valid %.4f  test %.4f  "
              "without the long copies (%s) %.4f  minutes %.1f" % (h, w, BIG_WEIGHTS / w, v, t, share, clean, minutes))
        print("  against dm-2048 with the second layer (1.1395) %+.2f %%; Mogrifier LSTM (1.146) %+.2f %%; "
              "Transformer-XL 12 layers (1.06) %+.2f %%" % (100 * (t / BIG - 1), 100 * (t / MOGRIFIER - 1),
                                                           100 * (t / TXL - 1)))
        if abs(t / BIG - 1) < 0.01:
            print("  A: within 1 % of 1.1395 -- waits for a second seed")
        else:
            print("  A: %s" % ("better than dm-2048 without the encyclopedia" if t < BIG else "not better"))
        print("  B: against dm-256 with the encyclopedia: test %+.2f %%, debug valid %+.2f %% -- %s" % (
            100 * price, 100 * price_dev,
            "the price grows with the passes" if price >= price_dev + 0.01 else
            "the price falls with the passes" if price <= price_dev - 0.01 else "the same price"))
        if t < BIG <= clean:
            print("  C: caveat -- without the long copies the test is not below 1.1395")


if __name__ == "__main__":
    main()
