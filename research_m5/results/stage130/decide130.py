"""Stage 130: the rules of README, named before the runs.  Where the reader stops being enough: dm-32 and dm-16 with
the foreign memory (seed 0, 11 epochs, valid), next to dm-64, dm-128 (stage 125) and dm-256 (stage 123).

  A. The state of the reader is almost not needed if dm-16 with the encyclopedia is within 2 % of dm-64 with it; there
     is a knee if it is worse by more than 5 %; between -- the narrowing costs, without a cliff.  dm-32 is printed next.
  B. dm-16 with the encyclopedia replaces the width if its valid is at least 1 % below dm-256 without it (1.2531, the
     mean of two seeds of stage 116); 1 % above or more -- worse; between -- level.
  C. The gain of the encyclopedia at dm-16 grows if it is larger than at dm-256 of seed 0 (8.74 %) by at least 1 point,
     shrinks if smaller by at least 1 point, else the same.
"""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
BYTES_256 = 1.2531  # stage 116, the mean of seeds 0 and 1 of dm-256 (bytes), 1.31 million weights
SEED0_256 = dict(foreign=(1.1439, 1.1541, 1364441), bytes=(1.2535, 1.2527, 1306706))  # stage 123, as decide125.py


def read(path):
    text = open(path).read()
    m = re.search(r"RESULT .* weights (\d+) valid ([0-9.]+)", text)
    c = re.search(r"valid without the long copies \(.*\): ([0-9.]+) bits", text)
    return float(m.group(2)), float(c.group(1)) if c else None, int(m.group(1))


def clean_of(path):
    out = {}
    for line in open(path):
        m = re.search(r"EVAL123 enwik8__dev-dm-(\d+)-e11-bytes\.keep valid ([0-9.]+), without .*\) ([0-9.]+)", line)
        if m:
            out[int(m.group(1))] = float(m.group(3))
    return out


def main():
    logs, logs125 = os.path.join(HERE, "logs"), os.path.join(HERE, "..", "stage125", "logs")
    clean = clean_of(os.path.join(logs125, "eval125.log"))
    clean.update(clean_of(os.path.join(logs, "eval130.log")))
    rows = {256: SEED0_256}
    for h, folder in ((128, logs125), (64, logs125), (32, logs), (16, logs)):
        f = read(os.path.join(folder, "enwik8__dev-dm-%d-e11-foreign.log" % h))
        path = os.path.join(folder, "enwik8__dev-dm-%d-e11-bytes.log" % h)
        b = read(path) if os.path.exists(path) else None
        rows[h] = dict(foreign=f, bytes=(b[0], clean.get(h), b[2]) if b else None)
    gain = {}
    print("width   weights with / without    valid with / without   gain     without the long copies")
    for h in (256, 128, 64, 32, 16):
        f, b = rows[h]["foreign"], rows[h]["bytes"]
        if b is None:
            print("dm-%-4d %9d / -               %.4f / -" % (h, f[2], f[0]))
            continue
        gain[h] = 100 * (1 - f[0] / b[0])
        print("dm-%-4d %9d / %-9d       %.4f / %.4f       %5.2f %%  %s" % (
            h, f[2], b[2], f[0], b[0], gain[h],
            "%.4f / %.4f  %5.2f %%" % (f[1], b[1], 100 * (1 - f[1] / b[1])) if f[1] and b[1] else "-"))
    print()
    base = rows[64]["foreign"][0]
    for h in (32, 16):
        print("dm-%d with the encyclopedia against dm-64 with it (%.4f): %+.2f %%" % (
            h, base, 100 * (rows[h]["foreign"][0] / base - 1)))
    d = 100 * (rows[16]["foreign"][0] / base - 1)
    print("A. %s" % ("the state of the reader is almost not needed (within 2 %)" if d <= 2 else
                     "a knee: dm-16 is worse by more than 5 %" if d > 5 else "the narrowing costs, without a cliff"))
    v = rows[16]["foreign"][0]
    d = 100 * (v / BYTES_256 - 1)
    print("B. dm-16 with the encyclopedia (%d weights, %.4f) against dm-256 without it (%.4f): %+.2f %% -> %s" % (
        rows[16]["foreign"][2], v, BYTES_256, d,
        "replaces the width" if d <= -1 else ("worse" if d >= 1 else "level, within 1 %")))
    d = gain[16] - gain[256]
    print("C. the gain at dm-16 (%.2f %%) against dm-256, seed 0 (%.2f %%): %+.2f points -> %s" % (
        gain[16], gain[256], d, "grows" if d >= 1 else ("shrinks" if d <= -1 else "the same within 1 point")))


if __name__ == "__main__":
    main()
