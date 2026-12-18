"""Stage 115: the rule named in README before the runs of dev115.sh.  m2 is the mean of the best valid of the two
seeds of the second guesses (stage 114, without attention), m3 that of the same cell with attention (dev115.sh).
Attention is taken if m3 <= 0.997 m2 (0.3 % fewer bits or more).

    python decide115.py      (prints the decision; exit code 2 if a log has no RESULT)
"""
import sys


def valid(path):
    try:
        for line in open(path, errors="replace"):
            if line.startswith("RESULT"):
                p = line.split()
                return float(p[p.index("valid") + 1])
    except FileNotFoundError:
        pass
    return None


old = [valid("../stage114/logs/dev/enwik8__dev-dm-256-e11-guesses5%s.log" % t) for t in ("", "-seed1")]
new = [valid("logs/dev/enwik8__dev-dm-256-e11-attend%s.log" % t) for t in ("", "-seed1")]
if None in old + new:
    print("no RESULT")
    sys.exit(2)
m2, m3 = sum(old) / 2, sum(new) / 2
print("second guesses: seed 0 %.4f, seed 1 %.4f, mean %.4f" % (old[0], old[1], m2))
print("with attention: seed 0 %.4f, seed 1 %.4f, mean %.4f" % (new[0], new[1], m3))
gain = (m2 - m3) / m2
print("attention: %.2f %% fewer bits -> %s" % (100 * gain, "take" if gain >= 0.003 else "leave"))
print("cell: %s" % ("--attend 1" if gain >= 0.003 else "--attend 0"))
