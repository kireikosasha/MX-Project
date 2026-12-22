"""Stage 131: the rules of README, named before the runs.  The same cells with the foreign memory of 900 MB (stage 123,
stage 125) and with the bigger one, seed 0, 11 epochs, valid.

  A. dm-256: more text takes more bits if valid with the bigger memory is at least 2 % below that with 900 MB (1.1439;
     the seeds of that cell differed by 0.97 %); between 1 % and 2 % the answer waits for a second seed; less than 1 %
     -- it does not add.
  B. dm-64: the same against 1.1684.
  C. A caveat if, without the places in long copies of the bigger text (mask131.py), the gain is less than half the
     full gain (both cells read on the same places).
"""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
OLD = {256: 1.1439, 64: 1.1684}  # stage 123 (seed 0) and stage 125, the memory of 900 MB
BYTES = {256: 1.2535, 64: None}  # the same cells without the encyclopedia, seed 0 (dm-64: stage 125, read below)


def read(path):
    text = open(path).read()
    m = re.search(r"RESULT .* weights (\d+) valid ([0-9.]+)", text)
    c = re.search(r"valid without the long copies \((.*) of valid\): ([0-9.]+) bits", text)
    return float(m.group(2)), float(c.group(2)), c.group(1), int(m.group(1))


def main():
    logs = os.path.join(HERE, "logs")
    old_clean = {}
    for line in open(os.path.join(logs, "eval131.log")):
        m = re.search(r"EVAL131 enwik8__dev-dm-(\d+)-e11-foreign\.keep valid ([0-9.]+), without .*\) ([0-9.]+)", line)
        if m:
            assert abs(float(m.group(2)) - OLD[int(m.group(1))]) < 2e-4, "the cell of 900 MB is not read as it was"
            old_clean[int(m.group(1))] = float(m.group(3))
    path = os.path.join(HERE, "..", "stage125", "logs", "enwik8__dev-dm-64-e11-bytes.log")
    BYTES[64] = float(re.search(r"RESULT .* valid ([0-9.]+)", open(path).read()).group(1))
    for rule, h in (("A", 256), ("B", 64)):
        v, clean, share, w = read(os.path.join(logs, "enwik8__dev-dm-%d-e11-big.log" % h))
        d, dc = 100 * (v / OLD[h] - 1), 100 * (clean / old_clean[h] - 1)
        print("dm-%d (%d weights): valid %.4f with the bigger memory, %.4f with 900 MB: %+.2f %%; without the long "
              "copies (%s of valid) %.4f and %.4f: %+.2f %%" % (h, w, v, OLD[h], d, share, clean, old_clean[h], dc))
        print("  the gain of the encyclopedia over the cell without it (%.4f): %.2f %% with 900 MB, %.2f %% with the "
              "bigger memory" % (BYTES[h], 100 * (1 - OLD[h] / BYTES[h]), 100 * (1 - v / BYTES[h])))
        print("  %s: %s" % (rule, "more text takes more bits" if d <= -2 else
                            "waits for a second seed (between 1 % and 2 %)" if d <= -1 else "it does not add"))
        if d < 0 and dc > d / 2:
            print("  C: caveat -- without the long copies the gain is less than half")


if __name__ == "__main__":
    main()
