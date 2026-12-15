"""Stage 114: the rule named in README before the runs of dev114d.sh.  Each of the three cells (1: the guesses,
3: lift, 5: the second guesses) has two seeds; m is the mean of the best valid of its two seeds.  The cell of the
long run starts as 1; it becomes 3 if m3 <= 0.997 m1; then it becomes 5 if m5 <= 0.997 m(the cell so far).

    python decide114d.py      (prints the decision; exit code 2 if a log has no RESULT)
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


NAMES = {1: "the guesses", 3: "lift", 5: "second guesses"}
v = {(g, s): valid("logs/dev/enwik8__dev-dm-256-e11-guesses%d%s.log" % (g, "-seed1" if s else ""))
     for g in (1, 3, 5) for s in (0, 1)}
if None in v.values():
    print("no RESULT")
    sys.exit(2)
m = {g: (v[g, 0] + v[g, 1]) / 2 for g in (1, 3, 5)}
for g in (1, 3, 5):
    print("%s: seed 0 %.4f, seed 1 %.4f, mean %.4f" % (NAMES[g], v[g, 0], v[g, 1], m[g]))
cell = 1
for g in (3, 5):
    gain = (m[cell] - m[g]) / m[cell]
    print("%s against %s: %.2f %% fewer bits -> %s" % (NAMES[g], NAMES[cell], 100 * gain,
                                                      "take" if gain >= 0.003 else "leave"))
    if gain >= 0.003:
        cell = g
print("cell: --guesses %d (%s)" % (cell, NAMES[cell]))
