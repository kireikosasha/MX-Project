"""Stage 164, a look after the run (not a rule): the same answers read by asis and by shuf -- who wrote what the
other did not, and how sure the difference of the rule is; the same by the place of the question on its page of
the school; and the two beside five (the ready device).

    python look164.py > logs/look.txt
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(R, "stage162"))
import decide162 as M  # noqa: E402

DATA = os.path.join(HERE, "data")
LN2 = math.log(2.0)


def sign(a, b):
    """Two-sided sign test: the chance of a split at least this uneven among a + b answers only one has written."""
    n, k = a + b, min(a, b)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n)


def pair(one, two, keys, names):
    only_1 = sum(one[k][0] and not two[k][0] for k in keys)
    only_2 = sum(two[k][0] and not one[k][0] for k in keys)
    both = sum(one[k][0] and two[k][0] for k in keys)
    bits = lambda rows: -sum(rows[k][1] for k in keys) / len(keys) / LN2
    return "of %d answers both wrote %d, only %s %d, only %s %d (%s - %s %+.1f points; a split this uneven by " \
           "chance: %.3f; either wrote %.1f %%); bits %.2f and %.2f" % (
               len(keys), both, names[0], only_1, names[1], only_2, names[1], names[0],
               100.0 * (only_2 - only_1) / len(keys), sign(only_1, only_2),
               100.0 * (both + only_1 + only_2) / len(keys), bits(one), bits(two))


def main():
    load = lambda path: [json.loads(l) for l in open(path)]
    share = lambda rows: 100.0 * sum(rows) / max(1, len(rows))
    alone = load(os.path.join(R, "stage162", "data", "alone-probes.jsonl"))
    find = [p for p in load(os.path.join(R, "stage156", "data", "find-probes.jsonl")) if p["cond"] == "given"]
    mine = lambda name: os.path.join(DATA, "ll", name)
    lone = {"asis": M.device_of(mine("asis.alone.npy"), alone), "shuf": M.device_of(mine("shuf.alone.npy"), alone),
            "five": M.device_of(os.path.join(R, "stage162", "data", "ll", "five.alone.npy"), alone)}
    given = {"asis": M.device_of(mine("asis.find.npy"), find), "shuf": M.device_of(mine("shuf.find.npy"), find),
             "five": M.device_of(os.path.join(R, "stage156", "data", "ll", "five.find.npy"), find)}

    for label, rows, probes in (("Every question alone on its page", lone, alone),
                                ("The questions as in the school (the page given)", given, find)):
        print(label)
        for part in ("test", "dev", "both"):
            some = [p for p in probes if part == "both" or p["part"] == part]
            print("  both halves" if part == "both" else "  the %s half" % part)
            print("    place  answers   asis   shuf   five   shuf - asis")
            for nth in list(range(5)) + [None]:
                keys = [(p["uuid"], p["cond"]) for p in some if nth is None or p["nth"] == nth]
                a, s, f = (share([rows[name][k][0] for k in keys]) for name in ("asis", "shuf", "five"))
                print("    %-5s  %7d  %5.1f  %5.1f  %5.1f  %+12.1f" % (
                    "all" if nth is None else str(nth + 1), len(keys), a, s, f, s - a))
            keys = [(p["uuid"], p["cond"]) for p in some]
            print("    asis and shuf: %s" % pair(rows["asis"], rows["shuf"], keys, ("asis", "shuf")))
            print("    shuf and five: %s" % pair(rows["shuf"], rows["five"], keys, ("shuf", "five")))
            keys = [(p["uuid"], p["cond"]) for p in some if p["nth"] == 0]
            print("    asis and shuf, the first question of a page: %s" % pair(
                rows["asis"], rows["shuf"], keys, ("asis", "shuf")))
            keys = [(p["uuid"], p["cond"]) for p in some if p["nth"] > 0]
            print("    asis and shuf, the later questions: %s" % pair(rows["asis"], rows["shuf"], keys, ("asis", "shuf")))


if __name__ == "__main__":
    main()
