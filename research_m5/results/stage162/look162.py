"""Stage 162, a look after the run (not a rule): by the place of the question on its page of the school, the device
and the reference in the layout of the school and alone; and how sure the differences of the rules are (the same
answers read by both: who wrote what the other did not).

    python look162.py > logs/look.txt
"""
import json
import math
import os

import decide162 as M

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "..")
DATA = os.path.join(HERE, "data")


def sign(a, b):
    """Two-sided sign test: the chance of a split at least this uneven among a + b answers only one has written."""
    n, k = a + b, min(a, b)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n)


def pair(dev, gpt, keys):
    """Words: how many answers only the device wrote, only the reference, both."""
    only_d = sum(dev[k][0] and not gpt[g][0] for k, g in keys)
    only_g = sum(gpt[g][0] and not dev[k][0] for k, g in keys)
    both = sum(dev[k][0] and gpt[g][0] for k, g in keys)
    return "of %d answers both wrote %d, only the device %d, only the reference %d (the difference %+.1f points; " \
           "a split this uneven by chance: %.3f)" % (len(keys), both, only_d, only_g,
                                                     100.0 * (only_g - only_d) / len(keys), sign(only_d, only_g))


def main():
    load = lambda path: [json.loads(l) for l in open(path)]
    share = lambda rows: 100.0 * sum(rows) / max(1, len(rows))
    find = load(os.path.join(R, "stage156", "data", "find-probes.jsonl"))
    alone = load(os.path.join(DATA, "alone-probes.jsonl"))
    edit = load(os.path.join(R, "stage159", "data", "edit-probes.jsonl"))
    d_find = M.device_of(os.path.join(R, "stage156", "data", "ll", "five.find.npy"), find)
    d_alone = M.device_of(os.path.join(DATA, "ll", "five.alone.npy"), alone)
    d_edit = M.device_of(os.path.join(R, "stage159", "data", "ll", "five.edit.npy"), edit)
    g_school = M.gpt_of(os.path.join(DATA, "gpt162.school.jsonl"))
    g_alone = M.gpt_of(os.path.join(DATA, "gpt162.alone.jsonl"))
    g_find = M.gpt_of(os.path.join(DATA, "gpt162.find.jsonl"))
    g_edit = M.gpt_of(os.path.join(DATA, "gpt162.edit.jsonl"))

    print("By the place of the question on its page of the school (written, %)")
    for part in ("dev", "test", "both"):
        rows = [p for p in alone if part == "both" or p["part"] == part]
        print("  both halves" if part == "both" else "  the %s half" % part)
        print("    place  answers   the device: school  alone  (alone - school)   the reference: school  alone  "
              "(alone - school)   the reference - the device: school  alone")
        for nth in list(range(5)) + [None]:
            ids = [p["uuid"] for p in rows if nth is None or p["nth"] == nth]
            a = share([d_find[(u, "given")][0] for u in ids])
            b = share([d_alone[(u, "alone")][0] for u in ids])
            c = share([g_school[(u, "squad")][0] for u in ids])
            e = share([g_alone[(u, "alone")][0] for u in ids])
            print("    %-5s  %7d   %18.1f  %5.1f  %+16.1f   %21.1f  %5.1f  %+16.1f   %34.1f  %+5.1f" % (
                "all" if nth is None else str(nth + 1), len(ids), a, b, b - a, c, e, e - c, c - a, e - b))

    print("The same answers, who wrote what (the test half unless said)")
    for part in ("test", "dev"):
        ids = [p["uuid"] for p in alone if p["part"] == part]
        print("  alone, the %s half: %s" % (part, pair(d_alone, g_alone, [((u, "alone"), (u, "alone")) for u in ids])))
        print("  the layout of the school, the %s half: %s" % (
            part, pair(d_find, g_school, [((u, "given"), (u, "squad")) for u in ids])))
        ids = [p["uuid"] for p in find if p["cond"] == "all" and p["part"] == part]
        print("  the page found among all, the %s half: %s" % (
            part, pair(d_find, g_find, [((u, "all"), (u, "all")) for u in ids])))
    ids = [p["uuid"] for p in alone]
    print("  alone, both halves: %s" % pair(d_alone, g_alone, [((u, "alone"), (u, "alone")) for u in ids]))
    for cond in ("plain", "swap", "made"):
        ids = [p["uuid"] for p in edit if p["cond"] == cond]
        print("  the edited page, %s: %s" % (cond, pair(d_edit, g_edit, [((u, cond), (u, cond)) for u in ids])))

    print("The edited page, answer by answer (the test half; plain -> swap)")
    ids = [p["uuid"] for p in edit if p["cond"] == "plain"]
    for name, rows in (("the device", d_edit), ("the reference", g_edit)):
        kept = sum(rows[(u, "plain")][0] and rows[(u, "swap")][0] for u in ids)
        lost = sum(rows[(u, "plain")][0] and not rows[(u, "swap")][0] for u in ids)
        won = sum(not rows[(u, "plain")][0] and rows[(u, "swap")][0] for u in ids)
        print("  %s: of %d answers written on the page as it is, %d are written when another answer is swapped in "
              "(%.2f), %d are not; %d more are written only swapped" % (name, kept + lost, kept,
                                                                      kept / max(1, kept + lost), lost, won))
    print("  greedy, the reference: plain %.1f %%, swap %.1f %% (%.2f), made %.1f %% (%.2f)" % (
        share([g_edit[(u, "plain")][2] for u in ids]), share([g_edit[(u, "swap")][2] for u in ids]),
        share([g_edit[(u, "swap")][2] for u in ids]) / share([g_edit[(u, "plain")][2] for u in ids]),
        share([g_edit[(u, "made")][2] for u in ids]),
        share([g_edit[(u, "made")][2] for u in ids]) / share([g_edit[(u, "plain")][2] for u in ids])))


if __name__ == "__main__":
    main()
