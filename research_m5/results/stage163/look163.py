"""Stage 163, a look after the run (not a rule): the same answers read by the readers of the stage -- who wrote what
the other did not, and how sure the difference of rule B is; the same by the place of the question on its page of
the school; the readers beside the first reading alone, three and five.

    python look163.py > logs/look.txt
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
           "chance: %.4f; either wrote %.1f %%); bits %.2f and %.2f" % (
               len(keys), both, names[0], only_1, names[1], only_2, names[1], names[0],
               100.0 * (only_2 - only_1) / len(keys), sign(only_1, only_2),
               100.0 * (both + only_1 + only_2) / len(keys), bits(one), bits(two))


def main():
    load = lambda path: [json.loads(l) for l in open(path)]
    share = lambda rows: 100.0 * sum(rows) / max(1, len(rows))
    alone = load(os.path.join(R, "stage162", "data", "alone-probes.jsonl"))
    find = [p for p in load(os.path.join(R, "stage156", "data", "find-probes.jsonl")) if p["cond"] == "given"]
    mine = lambda name: os.path.join(DATA, "ll", name)
    lone = {"first": M.device_of(mine("whole-6.alone.npy"), alone),
            "cross": M.device_of(mine("cross.alone.npy"), alone),
            "few": M.device_of(mine("few.alone.npy"), alone),
            "then": M.device_of(mine("then.alone.npy"), alone),
            "five": M.device_of(os.path.join(R, "stage162", "data", "ll", "five.alone.npy"), alone)}
    given = {"first": M.device_of(os.path.join(R, "stage156", "data", "ll", "whole-6.find.npy"), find),
             "cross": M.device_of(mine("cross.find.npy"), find),
             "few": M.device_of(mine("few.find.npy"), find),
             "then": M.device_of(mine("then.find.npy"), find),
             "three": M.device_of(os.path.join(R, "stage158", "data", "ll", "three.find.npy"), find),
             "five": M.device_of(os.path.join(R, "stage156", "data", "ll", "five.find.npy"), find)}
    words = lambda p: len(p["obj"].split())

    for label, rows, probes in (("The questions as in the school (the page given, find8)", given, find),
                                ("Every question alone on its page (alone8)", lone, alone)):
        names = [n for n in ("first", "cross", "few", "then", "three", "five") if n in rows]
        print(label)
        for part in ("test", "dev", "both"):
            some = [p for p in probes if part == "both" or p["part"] == part]
            print("  both halves" if part == "both" else "  the %s half" % part)
            print("    place  answers  " + "  ".join("%5s" % n for n in names) + "   then - few")
            for nth in list(range(5)) + [None]:
                keys = [(p["uuid"], p["cond"]) for p in some if nth is None or p["nth"] == nth]
                got = [share([rows[n][k][0] for k in keys]) for n in names]
                print("    %-5s  %7d  %s  %+11.1f" % (
                    "all" if nth is None else str(nth + 1), len(keys), "  ".join("%5.1f" % g for g in got),
                    got[names.index("then")] - got[names.index("few")]))
            keys = [(p["uuid"], p["cond"]) for p in some]
            print("    few and then: %s" % pair(rows["few"], rows["then"], keys, ("few", "then")))
            for said, pick in (("the first question of a page", lambda p: p["nth"] == 0),
                               ("the later questions", lambda p: p["nth"] > 0),
                               ("answers of one word", lambda p: words(p) == 1),
                               ("answers of two words or more", lambda p: words(p) > 1)):
                keys = [(p["uuid"], p["cond"]) for p in some if pick(p)]
                print("    few and then, %s: %s" % (said, pair(rows["few"], rows["then"], keys, ("few", "then"))))
            keys = [(p["uuid"], p["cond"]) for p in some]
            print("    the first reading alone and cross: %s" % pair(rows["first"], rows["cross"], keys,
                                                                    ("first", "cross")))
            print("    the first reading alone and few: %s" % pair(rows["first"], rows["few"], keys, ("first", "few")))
            print("    the first reading alone and then: %s" % pair(rows["first"], rows["then"], keys,
                                                                   ("first", "then")))
            print("    cross and then: %s" % pair(rows["cross"], rows["then"], keys, ("cross", "then")))
            if "three" in rows:
                print("    then and three: %s" % pair(rows["then"], rows["three"], keys, ("then", "three")))
            print("    then and five: %s" % pair(rows["then"], rows["five"], keys, ("then", "five")))


if __name__ == "__main__":
    main()
