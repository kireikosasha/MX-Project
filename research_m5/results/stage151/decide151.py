"""Stage 151: the answers by the rules of README.  The pointer of stage 146 taught in the whole school of real
questions (whole-1: one pass, whole-3: three passes; teach150.py) next to seek-squad of stage 146 (the school of stage
145 alone, six passes); the second readers on top of the one the dev half likes more (again-one: taught in the school
of stage 145, again-more: in it and two more texts) next to again-squad of stage 148.  All read the real questions,
the taught pages of the school of stage 145 and the test of enwik8.

    python decide151.py --choose   # which of whole-1 and whole-3 the dev half likes more (the last line is its name)
    python decide151.py            # the test half of the real questions
    python decide151.py --part dev # the same table for the half a round was chosen by (no rules)
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
for stage in ("stage148", "stage146", "stage145", "stage144"):
    sys.path.insert(0, os.path.join(HERE, "..", stage))
import decide144  # noqa: E402
import point146  # noqa: E402
import point148  # noqa: E402
import states144  # noqa: E402
from decide145 import LENGTHS, LN2, line_of, show  # noqa: E402

FIRSTS = ("whole-1", "whole-3")


def chosen_of(data, tell=None):
    """The first reading the dev half likes more: more answers written, then a cheaper answer."""
    best = None
    for name in FIRSTS:
        k = torch.load(os.path.join(data, "heads", name + ".pt"), weights_only=True, map_location="cpu")
        mark = (float(np.mean([d["written"] for d in k["dev"]])), -float(np.mean([d["bits"] for d in k["dev"]])))
        if tell:
            tell("%s: on the dev half written %.1f %%, an answer costs %.2f bits (kept round %d)" % (
                name, mark[0], -mark[1], k["epoch"]))
        if best is None or mark > best[0]:
            best = (mark, name)
    return best[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="test", choices=("test", "dev"))
    ap.add_argument("--data", default=os.path.join(HERE, "data"))
    ap.add_argument("--seek", default=os.path.join(HERE, "..", "stage146"), help="the folder of stage 146")
    ap.add_argument("--again", default=os.path.join(HERE, "..", "stage148"), help="the folder of stage 148")
    ap.add_argument("--school", default=os.path.join(HERE, "..", "stage145"), help="the folder of stage 145")
    ap.add_argument("--before", default=os.path.join(HERE, "..", "stage144"), help="the folder of stage 144")
    ap.add_argument("--law", default=os.path.join(HERE, "..", "stage150", "logs", "decision.txt"))
    ap.add_argument("--tuned", default=os.path.join(HERE, "..", "stage149", "logs", "decision.txt"))
    ap.add_argument("--rules", action="store_true", help="print the lines of the rules for the dev half too (a trial)")
    ap.add_argument("--choose", action="store_true")
    args = ap.parse_args()
    if args.choose:
        print(chosen_of(args.data, print))
        return
    best = chosen_of(args.data)
    counts = point146.counts_of(os.path.join(args.seek, "data", "word-counts.npz"))
    # a reader and the first reading under it (None: it is a first reading itself)
    readers = (("seek-squad", None), ("whole-1", None), ("whole-3", None), ("again-squad", "seek-squad"),
               ("again-one", best), ("again-more", best))

    def head_path(name):
        folder = args.seek if name == "seek-squad" else args.again if name == "again-squad" else None
        return os.path.join(folder, "data", "heads", name + ".pt") if folder else os.path.join(args.data, "heads", name + ".pt")

    def ll_path(name, text):
        if text != "squad-school" and name == "seek-squad":
            return os.path.join(args.seek, "data", "ll", "%s.%s.npy" % (name, text))
        if text != "squad-school" and name == "again-squad":
            return os.path.join(args.again, "data", "ll", "%s.%s.npy" % (name, text))
        return os.path.join(args.data, "ll", "%s.%s.npy" % (name, text))

    kept = {}
    for name, under in readers:
        if os.path.exists(head_path(name)):
            k = torch.load(head_path(name), weights_only=True, map_location="cpu")
            kept[name] = k["epoch"]
            if under is not None and name != "again-squad":
                assert k["first"] == best + ".pt", "%s was taught on top of %s, not %s" % (name, k["first"], best)

    def measure(text, probes):
        """For every reader that has read the text: (written, bits, the middle answer, >0.1, >0.5, the first choice)."""
        points = states144.load(os.path.join(args.school, "data", "states", text))
        words = point146.Words(points, counts)
        every = [(p["uuid"], p["cond"]) for p in probes]
        wordy = [(p["uuid"], p["cond"]) for p in probes if point146.IS_WORD[p["obj"].encode()[0]]]
        rows, sums = {"the cell alone": line_of(decide144.sums_of(points.ll, probes), every) + (None,)}, {}
        for name, under in readers:
            if not (os.path.exists(ll_path(name, text)) and os.path.exists(head_path(name))):
                continue
            sums[name] = decide144.sums_of(np.load(ll_path(name, text)), probes)
            if under is None:
                seen = point146.look(point146.head_of(head_path(name))[0], points, words, probes)
            else:
                reader, k = point148.again_of(head_path(name))
                seen = point148.look(point146.head_of(head_path(under))[0], reader, points, words, probes, k["tau"])[1]
            rows[name] = line_of(sums[name], every) + (100 * float(np.mean([seen[k][2] for k in wordy])),)
        return rows, sums, len(wordy)

    def tell(rows, wordy):
        for label, got in rows.items():
            line = show(label, got[:5])
            if got[5] is not None:
                line += "; the first choice is the first word of the answer at %5.1f %% (of %d)" % (got[5], wordy)
            if label in kept:
                line += "; kept round %d" % kept[label]
            print(line)

    with open(os.path.join(args.school, "data", "school-probes.jsonl")) as fh:
        rows = list(map(json.loads, fh))
    probes = [p for p in rows if p["split"] == "valid" and p["part"] == args.part]
    taught = [p for p in rows if p["split"] == "test"]
    for p in probes:
        p["words"] = len(p["obj"].split())
    print("the dev half likes %s more: the second readers stand on it" % best)

    new, sums, wordy = measure("squad-valid", probes)
    print("real questions, the %s half: %d answers of %d pages" % (args.part, len(probes), sum(p["nth"] == 0 for p in probes)))
    tell(new, wordy)
    for what, pick in LENGTHS:
        ks = [(p["uuid"], p["cond"]) for p in probes if pick(p["words"])]
        print("  answers of %s (%d)" % (what, len(ks)))
        for name, _ in readers:
            if name in sums:
                print(show(name, line_of(sums[name], ks)))

    old, _, wordy = measure("squad-school", taught)
    print("the taught pages of the school of stage 145: %d answers of %d pages" % (len(taught), sum(p["nth"] == 0 for p in taught)))
    tell(old, wordy)

    plain = {}
    for name, _ in readers:
        if os.path.exists(ll_path(name, "enwik8-test")):
            plain[name] = -np.load(ll_path(name, "enwik8-test")).astype(np.float64).mean() / LN2
    if plain:
        cell = -states144.load(os.path.join(args.before, "data", "states", "enwik8-test")).ll.mean() / LN2
        print("the test of enwik8: the cell alone %.4f; %s" % (cell, "; ".join("%s %.4f" % kv for kv in plain.items())))
    for path, starts in ((args.law, ("  C: ",)), (args.tuned, ("  A: ", "  B: "))):
        if os.path.exists(path):
            with open(path) as fh:
                for line in fh:
                    if line.startswith(starts):
                        print("%s says:%s" % (os.path.basename(os.path.dirname(os.path.dirname(path))), line.rstrip()[1:]))

    if args.part != "test" and not args.rules:
        return
    names = [name for name, _ in readers]
    if any(n not in new or n not in old for n in names) or "again-more" not in plain or "again-squad" not in plain:
        print("a reader has not read: no rules")
        return
    print("The rules of README (the %s half of the real questions, the taught pages, the test of enwik8)" % args.part)
    s, w1, w3, a0, a1, am = (new[n] for n in names)

    def step(label, got, base, big, small):
        dw, db = got[0] - base[0], base[1] - got[1]
        return dw, db, "%s: written %.1f %% against %.1f %% (%+.1f), the answer costs %.2f bits against %.2f (%.2f less)" % (
            label, got[0], base[0], dw, got[1], base[1], db), dw >= big[0] and db >= big[1], dw < small[0] and db < small[1]

    dw, db, line, yes, no = step("whole-3 against seek-squad", w3, s, (4, 0.30), (1.5, 0.10))
    print("  A: %s: %s" % (line, "the school feeds" if yes else "the school does not feed" if no else "the school feeds weakly"))
    dw, db, line, yes, _ = step("whole-1 against seek-squad", w1, s, (2, 0.15), (0, 0))
    worse = dw <= -2 and db <= -0.15
    print("  B: %s: %s" % (line, "new pages are better than passes over the same ones" if yes else
                           "passes over the same pages are better" if worse else "almost no difference"))
    dw, db, line, yes, no = step("again-more against again-squad", am, a0, (4, 0.30), (1.5, 0.10))
    print("  C: %s: %s; %s" % (line, "reads" if am[0] >= 50 else "reads partly" if am[0] >= 20 else "does not read",
                               "the bigger school lifts both readings" if yes else
                               "the bigger school does not lift both readings" if no else "lifts them weakly"))
    gaps = {n: (old[n][5] - new[n][5], old[n][0] - new[n][0]) for n in names}
    print("  D: the taught pages against the %s half, the first choice (and written), points: %s: %s" % (
        args.part, "; ".join("%s %+.1f (%+.1f)" % ((n,) + gaps[n]) for n in names),
        "the whole school closes the gap" if gaps["whole-3"][0] <= 0.5 * gaps["seek-squad"][0] else "the gap stays"))
    d = 100 * (plain["again-more"] / plain["again-squad"] - 1)
    print("  E: the test of enwik8 with again-more %.4f, with again-squad %.4f (%+.2f %%): %s" % (
        plain["again-more"], plain["again-squad"], d,
        "the bigger school costs plain reading" if d >= 0.1 else "helps plain reading" if d <= -0.1 else "costs nothing"))
    print("  F: the second reader on top of %s: taught in the school of stage 145 alone %.1f %% and %.2f bits, in three "
          "texts %.1f %% and %.2f bits; its first reading alone %.1f %% and %.2f bits; the first choice: %.1f %%, "
          "%.1f %%, %.1f %%" % (best, a1[0], a1[1], am[0], am[1], new[best][0], new[best][1], a1[5], am[5], new[best][5]))


if __name__ == "__main__":
    main()
