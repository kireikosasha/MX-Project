"""Stage 132: the rules of README, named before the run.  The cell of stage 124 (dm-256 with the second LSTM, seed 0,
33 epochs) with the foreign memory of 900 MB (test 1.0926) and with the bigger one of stage 131, standard test.

  A. More text takes more bits on the standard test if the test with the bigger memory is at least 2 % below 1.0926;
     between 1 % and 2 % the answer waits for a second seed; less than 1 % -- it does not add.
  B. The gain holds from the debug runs to the test if the two differ by less than 1 point (stage 131, valid, 11
     epochs, against this test); it is smaller on the test if lower by 1 point or more, bigger if higher.
  C. A caveat if, without the places of the test in long copies of the bigger text (mask131.py; all the cells read on
     the same places), the gain over 900 MB is less than half the full gain.
"""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
OLD, CONTROL = 1.0926, 1.1773  # stage 124: with the memory of 900 MB and without the encyclopedia
OLD_DEV = 1.1439  # stage 123, the same cell with 900 MB, seed 0, 11 epochs, valid
PUBLISHED = (("dm-2048 with the second layer, no encyclopedia, 26.1 M weights", 1.1395),
             ("Mogrifier LSTM, 48 M", 1.146), ("Transformer-XL 12 layers, 41 M", 1.06),
             ("Transformer-XL 18 layers, 88 M", 1.03), ("Transformer-XL 24 layers, 277 M", 0.99))


def main():
    logs = os.path.join(HERE, "logs")
    text = open(os.path.join(logs, "enwik8__rotate124-big-s256-depth2-dm-256-e33.log")).read()
    m = re.search(r"RESULT .* weights (\d+) valid ([0-9.]+) test ([0-9.]+) minutes ([0-9.]+)", text)
    c = re.search(r"test without the long copies \((.*) of test\): ([0-9.]+) bits", text)
    w, v, t, minutes, share, clean = int(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4)), \
        c.group(1), float(c.group(2))
    old_clean = control_clean = None
    for line in open(os.path.join(logs, "eval132.log")):
        e = re.search(r"EVAL132 (\S+) test ([0-9.]+), without .*\) ([0-9.]+)", line)
        if e and "foreign" in e.group(1):
            assert abs(float(e.group(2)) - OLD) < 2e-4, "the cell of 900 MB is not read as it was"
            old_clean = float(e.group(3))
        elif e:
            assert abs(float(e.group(2)) - CONTROL) < 2e-4, "the control is not read as it was"
            control_clean = float(e.group(3))
    dev = open(os.path.join(HERE, "..", "stage131", "logs", "enwik8__dev-dm-256-e11-big.log")).read()
    dev = float(re.search(r"RESULT .* valid ([0-9.]+)", dev).group(1))
    d, dc, dd = 100 * (t / OLD - 1), 100 * (clean / old_clean - 1), 100 * (dev / OLD_DEV - 1)
    print("dm-256 with the bigger memory  weights %d  valid %.4f  test %.4f  without the long copies (%s of test) "
          "%.4f  minutes %.1f" % (w, v, t, share, clean, minutes))
    print("  with 900 MB (stage 124): test %.4f, on the same places %.4f; without the encyclopedia: %.4f and %.4f" % (
        OLD, old_clean, CONTROL, control_clean))
    print("  against 900 MB: %+.2f %% on the test, %+.2f %% without the long copies; on the debug runs %+.2f %%" % (
        d, dc, dd))
    print("  the gain of the encyclopedia over the cell without it: %.2f %% with 900 MB, %.2f %% with the bigger "
          "memory; without the long copies %.2f %% and %.2f %%" % (
              100 * (1 - OLD / CONTROL), 100 * (1 - t / CONTROL), 100 * (1 - old_clean / control_clean),
              100 * (1 - clean / control_clean)))
    for name, bits in PUBLISHED:
        print("  against %s (%.4f): %+.2f %%, without the long copies %+.2f %%" % (
            name, bits, 100 * (t / bits - 1), 100 * (clean / bits - 1)))
    print("A: %s" % ("more text takes more bits on the standard test" if d <= -2 else
                     "waits for a second seed (between 1 % and 2 %)" if d <= -1 else "it does not add"))
    print("B: %s" % ("the gain holds on the test" if abs(d - dd) < 1 else
                     "the gain is smaller on the test" if d > dd else "the gain is bigger on the test"))
    if d < 0 and dc > d / 2:
        print("C: caveat -- without the long copies the gain is less than half")


if __name__ == "__main__":
    main()
