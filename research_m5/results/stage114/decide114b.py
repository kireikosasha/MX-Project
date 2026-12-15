"""Stage 114: the rule named in README before the runs of dev114b.sh, applied to their logs.
Each change ("ahead", --guesses 2; "lift", --guesses 3) is taken if its best valid is at least 0.5 % below that of
the cell with the guesses on the same check (--guesses 1).  If both are taken, their sum (--guesses 4) is taken if
its valid is below the better of the two, else the better of the two.

    python decide114b.py      (prints the decision; exit code 2 if a needed log has no RESULT)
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


NAMES = {1: "the guesses", 2: "ahead", 3: "lift", 4: "ahead and lift"}
v = {g: valid("logs/dev/enwik8__dev-dm-256-e11-guesses%d.log" % g) for g in (1, 2, 3, 4)}
if any(v[g] is None for g in (1, 2, 3)):
    print("no RESULT")
    sys.exit(2)
taken = []
for g in (2, 3):
    gain = (v[1] - v[g]) / v[1]
    take = gain >= 0.005
    print("%s: valid %.4f against %.4f, %.2f %% fewer bits -> %s" % (NAMES[g], v[g], v[1], 100 * gain,
                                                                    "take" if take else "leave"))
    if take:
        taken.append(g)
if len(taken) == 2:
    if v[4] is None:
        print("both taken: run their sum (MX_BOTH=1 dev114b.sh)")
        sys.exit(2)
    better = min(taken, key=lambda g: v[g])
    choice = 4 if v[4] < v[better] else better
    print("sum: valid %.4f against %.4f -> %s" % (v[4], v[better], NAMES[choice]))
else:
    choice = taken[0] if taken else 1
print("cell: --guesses %d (%s)" % (choice, NAMES[choice]))
