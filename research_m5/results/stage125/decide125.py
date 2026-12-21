"""Stage 125: the rules of README.  How the gain of the encyclopedia and the bits depend on the width of the reader:
dm-128 and dm-64 with the foreign memory and without it (seed 0, 11 epochs, valid), next to dm-256 of stage 123."""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
BYTES_256 = 1.2531  # stage 116, the mean of seeds 0 and 1 of dm-256 (bytes), 1.31 million weights
BIG = 1.1834  # dm-2048 with the second layer of 512 (rotate116h), valid after 33 epochs, 26.1 million weights
# dm-256 seed 0 (stage 123): valid, valid without the long copies, weights
SEED0_256 = dict(foreign=(1.1439, 1.1541, 1364441), bytes=(1.2535, 1.2527, 1306706))


def read(path):
    text = open(path).read()
    m = re.search(r"RESULT .* weights (\d+) valid ([0-9.]+)", text)
    c = re.search(r"valid without the long copies \(.*\): ([0-9.]+) bits", text)
    return float(m.group(2)), float(c.group(1)) if c else None, int(m.group(1))


def main():
    logs = os.path.join(HERE, "logs")
    clean = {}
    for line in open(os.path.join(logs, "eval125.log")):
        m = re.search(r"EVAL123 enwik8__dev-dm-(\d+)-e11-bytes\.keep valid ([0-9.]+), without .*\) ([0-9.]+)", line)
        if m:
            clean[int(m.group(1))] = float(m.group(3))
    rows = {256: SEED0_256}
    for h in (128, 64):
        f = read(os.path.join(logs, "enwik8__dev-dm-%d-e11-foreign.log" % h))
        b = read(os.path.join(logs, "enwik8__dev-dm-%d-e11-bytes.log" % h))
        rows[h] = dict(foreign=f, bytes=(b[0], clean.get(h), b[2]))
    gain, gain_clean = {}, {}
    print("width   weights with / without    valid with / without   gain     without the long copies")
    for h in (256, 128, 64):
        f, b = rows[h]["foreign"], rows[h]["bytes"]
        gain[h] = 100 * (1 - f[0] / b[0])
        gain_clean[h] = 100 * (1 - f[1] / b[1]) if f[1] and b[1] else None
        print("dm-%-4d %9d / %-9d       %.4f / %.4f       %5.2f %%  %s" % (
            h, f[2], b[2], f[0], b[0], gain[h],
            "%.4f / %.4f  %5.2f %%" % (f[1], b[1], gain_clean[h]) if gain_clean[h] is not None else "-"))
    print()
    for h in (128, 64):
        v = rows[h]["foreign"][0]
        d = 100 * (v / BYTES_256 - 1)
        word = "replaces the width" if d <= -1 else ("worse" if d >= 1 else "level, within 1 %")
        print("A. dm-%d with the encyclopedia (%d weights) against dm-256 without it (%.4f): %+.2f %% -> %s" % (
            h, rows[h]["foreign"][2], BYTES_256, d, word))
    d = gain[64] - gain[256]
    word = "grows" if d >= 1 else ("shrinks" if d <= -1 else "the same within 1 point")
    print("B. the gain at dm-64 (%.2f %%) against dm-256, seed 0 (%.2f %%): %+.2f points -> %s; dm-128: %.2f %%" % (
        gain[64], gain[256], d, word, gain[128]))
    v = rows[128]["foreign"][0]
    print("C. dm-128 with the encyclopedia (%.4f) against dm-2048 with the second layer without it (%.4f, 33 epochs): "
          "%+.2f %% -> %s" % (v, BIG, 100 * (v / BIG - 1), "not worse" if v <= BIG else "worse"))


if __name__ == "__main__":
    main()
