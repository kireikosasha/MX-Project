"""Stage 123: the rule of README.  The cell with the foreign memory is taken if the mean of its two seeds on valid is
at least 1 % below that of the cell of stage 116 (bytes, the same network without the foreign memory)."""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
BYTES = {0: 1.2535, 1: 1.2527}  # stage 116, logs/dev/enwik8__dev-dm-256-e11-bytes*.log


def read(path):
    text = open(path).read()
    valid = float(re.search(r"RESULT .* valid ([0-9.]+)", text).group(1))
    m = re.search(r"valid without the long copies \(.*\): ([0-9.]+) bits", text)
    return valid, float(m.group(1)) if m else None


def main():
    logs = os.path.join(HERE, "logs", "dev")
    foreign = {s: read(os.path.join(logs, "enwik8__dev-dm-256-e11-foreign%s.log" % ("" if s == 0 else "-seed%d" % s)))
               for s in (0, 1)}
    clean = {}
    path = os.path.join(logs, "eval123.log")
    if os.path.exists(path):
        for line in open(path):
            m = re.search(r"EVAL123 \S+bytes(-seed1)?\.keep valid ([0-9.]+), without .*\) ([0-9.]+)", line)
            if m:
                clean[1 if m.group(1) else 0] = float(m.group(3))
    b = sum(BYTES.values()) / 2
    f = sum(v[0] for v in foreign.values()) / 2
    print("bytes (stage 116)   seed 0 %.4f  seed 1 %.4f  mean %.4f" % (BYTES[0], BYTES[1], b))
    print("foreign             seed 0 %.4f  seed 1 %.4f  mean %.4f" % (foreign[0][0], foreign[1][0], f))
    print("foreign against bytes: %+.2f %%" % (100 * (f / b - 1)))
    if len(clean) == 2 and all(v[1] is not None for v in foreign.values()):
        cb = sum(clean.values()) / 2
        cf = sum(v[1] for v in foreign.values()) / 2
        print("without the long copies: bytes %.4f, foreign %.4f: %+.2f %%" % (cb, cf, 100 * (cf / cb - 1)))
    print("cell: %s" % ("foreign" if f <= 0.99 * b else "bytes"))


if __name__ == "__main__":
    main()
