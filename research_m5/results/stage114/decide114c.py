"""Stage 114: the rule named in README before the runs of dev114c.sh, applied to their logs.
The second guesses (--guesses 5) are taken if their best valid is at least 0.3 % below that of "lift"
(--guesses 3, seed 0) and the gain is larger than the difference between the two seeds of "lift".

    python decide114c.py      (prints the decision; exit code 2 if a log has no RESULT)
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


lift = valid("logs/dev/enwik8__dev-dm-256-e11-guesses3.log")
seed1 = valid("logs/dev/enwik8__dev-dm-256-e11-guesses3-seed1.log")
second = valid("logs/dev/enwik8__dev-dm-256-e11-guesses5.log")
if None in (lift, seed1, second):
    print("no RESULT")
    sys.exit(2)
gain, spread = lift - second, abs(lift - seed1)
take = gain / lift >= 0.003 and gain > spread
print("lift %.4f (seed 1: %.4f, spread %.4f = %.2f %%); second guesses %.4f: %.2f %% fewer bits -> %s" % (
    lift, seed1, spread, 100 * spread / lift, second, 100 * gain / lift, "take" if take else "leave"))
print("cell: --guesses %d (%s)" % ((5, "second guesses") if take else (3, "lift")))
