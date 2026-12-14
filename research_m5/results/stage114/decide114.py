"""Stage 114: the rule named in README before the runs, applied to the logs of dev114.sh:
the guesses are taken if the best valid of the cell with them is at least 0.5 % below that of the cell without.

    python decide114.py      (prints "take" or "leave"; exit code 0 for take, 1 for leave, 2 if a log has no RESULT)
"""
import sys


def valid(path):
    for line in open(path, errors="replace"):
        if line.startswith("RESULT"):
            p = line.split()
            return float(p[p.index("valid") + 1])
    return None


without, with_ = (valid("logs/dev/enwik8__dev-dm-256-e11-guesses%d.log" % g) for g in (0, 1))
if without is None or with_ is None:
    print("no RESULT")
    sys.exit(2)
gain = (without - with_) / without
take = gain >= 0.005
print("valid without %.4f, with the guesses %.4f: %.2f %% fewer bits -> %s" % (without, with_, 100 * gain,
                                                                            "take" if take else "leave"))
sys.exit(0 if take else 1)
