"""Stage 166, a look after the run (not a rule): the same answers read by the devices of the stage on both halves of
the real questions -- who wrote what the other did not; the same by the place of the question on its page of the
school; the first readings alone; the devices beside the readers of stage 164 (on whole-6) and five.

    python look166.py > logs/look.txt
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
    old = lambda name: os.path.join(R, "stage164", "data", "ll", name)
    lone = {"w6": M.device_of(old("whole-6.alone.npy"), alone),
            "f-asis": M.device_of(mine("first-asis.alone.npy"), alone),
            "f-shuf": M.device_of(mine("first-shuf.alone.npy"), alone),
            "asis": M.device_of(old("asis.alone.npy"), alone),
            "shuf": M.device_of(old("shuf.alone.npy"), alone),
            "asis2": M.device_of(mine("asis2.alone.npy"), alone),
            "shuf2": M.device_of(mine("shuf2.alone.npy"), alone),
            "five": M.device_of(os.path.join(R, "stage162", "data", "ll", "five.alone.npy"), alone)}
    given = {"w6": M.device_of(os.path.join(R, "stage156", "data", "ll", "whole-6.find.npy"), find),
             "asis": M.device_of(old("asis.find.npy"), find),
             "shuf": M.device_of(old("shuf.find.npy"), find),
             "asis2": M.device_of(mine("asis2.find.npy"), find),
             "shuf2": M.device_of(mine("shuf2.find.npy"), find),
             "five": M.device_of(os.path.join(R, "stage156", "data", "ll", "five.find.npy"), find)}
    words = lambda p: len(p["obj"].split())
    print("w6: the first reading whole-6 alone; f-asis, f-shuf: the first readings of this stage alone; asis, shuf: "
          "the readers of stage 164 on whole-6; asis2, shuf2: the devices of this stage; five: the ready device")

    for label, rows, probes in (("Every question alone on its page (alone8)", lone, alone),
                                ("The questions as in the school (the page given, find8)", given, find)):
        names = [n for n in ("w6", "f-asis", "f-shuf", "asis", "shuf", "asis2", "shuf2", "five") if n in rows]
        print(label)
        for part in ("test", "dev", "both"):
            some = [p for p in probes if part == "both" or p["part"] == part]
            print("  both halves" if part == "both" else "  the %s half" % part)
            print("    place  answers  " + "  ".join("%6s" % n for n in names) + "   shuf2 - asis2   shuf - asis")
            for nth in list(range(5)) + ["later", None]:
                keys = [(p["uuid"], p["cond"]) for p in some
                        if nth is None or (p["nth"] > 0 if nth == "later" else p["nth"] == nth)]
                got = [share([rows[n][k][0] for k in keys]) for n in names]
                print("    %-5s  %7d  %s  %+14.1f  %+12.1f" % (
                    "all" if nth is None else nth if nth == "later" else str(nth + 1), len(keys),
                    "  ".join("%6.1f" % g for g in got), got[names.index("shuf2")] - got[names.index("asis2")],
                    got[names.index("shuf")] - got[names.index("asis")]))
            bits = lambda n, keys: -sum(rows[n][k][1] for k in keys) / len(keys) / LN2
            keys = [(p["uuid"], p["cond"]) for p in some]
            print("    bits   %7d  %s" % (len(keys), "  ".join("%6.2f" % bits(n, keys) for n in names)))
            for a, b in (("asis2", "shuf2"), ("asis", "shuf")):
                print("    %s and %s: %s" % (a, b, pair(rows[a], rows[b], keys, (a, b))))
                for said, pick in (("the first question of a page", lambda p: p["nth"] == 0),
                                   ("the later questions", lambda p: p["nth"] > 0),
                                   ("answers of one word", lambda p: words(p) == 1),
                                   ("answers of two words or more", lambda p: words(p) > 1)):
                    part_keys = [(p["uuid"], p["cond"]) for p in some if pick(p)]
                    print("    %s and %s, %s: %s" % (a, b, said, pair(rows[a], rows[b], part_keys, (a, b))))
            if "f-asis" in rows:
                for a, b in (("f-asis", "f-shuf"), ("w6", "f-asis"), ("w6", "f-shuf"), ("f-asis", "asis2"),
                             ("f-shuf", "shuf2")):
                    print("    %s and %s: %s" % (a, b, pair(rows[a], rows[b], keys, (a, b))))
                later = [(p["uuid"], p["cond"]) for p in some if p["nth"] > 0]
                start = [(p["uuid"], p["cond"]) for p in some if p["nth"] == 0]
                print("    f-asis and f-shuf, the first question of a page: %s" % pair(
                    rows["f-asis"], rows["f-shuf"], start, ("f-asis", "f-shuf")))
                print("    f-asis and f-shuf, the later questions: %s" % pair(
                    rows["f-asis"], rows["f-shuf"], later, ("f-asis", "f-shuf")))
            for a, b in (("asis", "asis2"), ("shuf", "shuf2"), ("asis2", "five"), ("shuf2", "five"),
                         ("asis2", "shuf"), ("asis", "shuf2")):
                print("    %s and %s: %s" % (a, b, pair(rows[a], rows[b], keys, (a, b))))


if __name__ == "__main__":
    main()
