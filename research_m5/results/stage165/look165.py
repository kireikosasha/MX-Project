"""Stage 165, a look after the run (not a rule): the same answers read by the reference taught in the school as it is
(stage 162) and by the reference taught in the school without the hint of the place (this stage) -- who wrote what
the other did not, and how sure the differences of the rules are; the same by the place of the question on its page
of the school; and the reference of this stage beside the device (five).

    python look165.py > logs/look.txt
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(R, "stage162"))
import decide162 as M  # noqa: E402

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
    return "of %d answers both wrote %d, only %s %d, only %s %d (%s - %s %+.2f points; a split this uneven by " \
           "chance: %.4f; either wrote %.1f %%); bits %.2f and %.2f" % (
               len(keys), both, names[0], only_1, names[1], only_2, names[1], names[0],
               100.0 * (only_2 - only_1) / len(keys), sign(only_1, only_2),
               100.0 * (both + only_1 + only_2) / len(keys), bits(one), bits(two))


def main():
    load = lambda path: [json.loads(l) for l in open(path)]
    share = lambda rows: 100.0 * sum(rows) / max(1, len(rows))
    old = lambda name: M.gpt_of(os.path.join(R, "stage162", "data", "gpt162.%s.jsonl" % name))
    new = lambda name: M.gpt_of(os.path.join(HERE, "data", "gpt165.%s.jsonl" % name))
    as_school = lambda rows: {(u, "given"): v for (u, _), v in rows.items()}
    alone = load(os.path.join(R, "stage162", "data", "alone-probes.jsonl"))
    find = load(os.path.join(R, "stage156", "data", "find-probes.jsonl"))
    edit = load(os.path.join(R, "stage159", "data", "edit-probes.jsonl"))
    found = M.device_of(os.path.join(R, "stage156", "data", "ll", "five.find.npy"), find)
    lone = {"as is": old("alone"), "shuf": new("alone"),
            "five": M.device_of(os.path.join(R, "stage162", "data", "ll", "five.alone.npy"), alone)}
    given = {"as is": as_school(old("school")), "shuf": as_school(new("school")), "five": found}
    names = ("as is", "shuf")

    for label, rows, probes in (("Every question alone on its page", lone, alone),
                                ("The questions as in the school (the page given)", given,
                                 [p for p in find if p["cond"] == "given"])):
        print(label)
        for part in ("test", "dev", "both"):
            some = [p for p in probes if part == "both" or p["part"] == part]
            print("  both halves" if part == "both" else "  the %s half" % part)
            print("    place  answers  as is   shuf   five   shuf - as is   shuf - five")
            for nth in list(range(5)) + [None]:
                keys = [(p["uuid"], p["cond"]) for p in some if nth is None or p["nth"] == nth]
                a, s, f = (share([rows[name][k][0] for k in keys]) for name in ("as is", "shuf", "five"))
                print("    %-5s  %7d  %5.1f  %5.1f  %5.1f  %+13.1f  %+12.1f" % (
                    "all" if nth is None else str(nth + 1), len(keys), a, s, f, s - a, s - f))
            for what, keep in (("all", lambda p: True), ("the first question of a page", lambda p: p["nth"] == 0),
                               ("the later questions", lambda p: p["nth"] > 0)):
                keys = [(p["uuid"], p["cond"]) for p in some if keep(p)]
                print("    the references, %s: %s" % (what, pair(rows["as is"], rows["shuf"], keys, names)))
            for what, keep in (("all", lambda p: True), ("the first question of a page", lambda p: p["nth"] == 0),
                               ("the later questions", lambda p: p["nth"] > 0)):
                keys = [(p["uuid"], p["cond"]) for p in some if keep(p)]
                print("    five and the reference without the hint, %s: %s" % (
                    what, pair(rows["five"], rows["shuf"], keys, ("five", "shuf"))))

    print("The page a search found (up to five questions on a page)")
    one, two = old("find"), new("find")
    for cond in ("all", "valid"):
        for part in ("test", "dev"):
            keys = [(p["uuid"], p["cond"]) for p in find if p["cond"] == cond and p["part"] == part]
            print("  %s, the %s half" % (cond, part))
            print("    the references: %s" % pair(one, two, keys, names))
            print("    five and the reference without the hint: %s" % pair(found, two, keys, ("five", "shuf")))

    print("The page that was edited (the test half, every question alone on its page)")
    one, two = old("edit"), new("edit")
    edited = M.device_of(os.path.join(R, "stage159", "data", "ll", "five.edit.npy"), edit)
    for cond in ("plain", "swap", "made"):
        keys = [(p["uuid"], p["cond"]) for p in edit if p["cond"] == cond]
        print("  %s" % cond)
        print("    the references: %s" % pair(one, two, keys, names))
        print("    five and the reference without the hint: %s" % pair(edited, two, keys, ("five", "shuf")))


if __name__ == "__main__":
    main()
