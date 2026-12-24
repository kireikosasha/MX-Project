"""Stage 154: the answers by the rules of README.  The second reader of stage 148 (point148.py, unchanged) on top of
whole-3 of stage 151, taught in the same three school texts as again-more of stage 151, in four more forms:
look-more (every word of the run looks at the first 24 words of the question), wide-more (128 units instead of 64),
wide-look (both), long-more (the reader of again-more with three times the rounds).  All read the real questions and the taught pages of the school of stage 145; the one the dev half
likes most reads the test of enwik8.

    python decide154.py --choose   # which of the new readers the dev half likes most (the last line is its name)
    python decide154.py            # the test half of the real questions
    python decide154.py --part dev # the same table for the half an epoch was chosen by (no rules)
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

FIRST = "whole-3"
BASE = "again-more"
NEW = ("look-more", "wide-more", "wide-look", "long-more")
TUNED = (37.7, 4.24)  # stage 149, the test half: GPT-2 small after the school of stage 145
CELL_WEIGHTS = 1364441


def mark_of(path):
    k = torch.load(path, weights_only=True, map_location="cpu")
    return (float(np.mean([d[0] for d in k["dev"]])), -float(np.mean([d[1] for d in k["dev"]]))), k["epoch"]


def chosen_of(data, old, tell=None):
    """The new reader the dev half likes most (more answers written, then a cheaper answer), and whether the dev half
    likes it more than again-more."""
    best = None
    for name in NEW:
        path = os.path.join(data, "heads", name + ".pt")
        if not os.path.exists(path):
            continue
        mark, epoch = mark_of(path)
        if tell:
            tell("%s: on the dev half written %.1f %%, an answer costs %.2f bits (kept epoch %d)" % (
                name, mark[0], -mark[1], epoch))
        if best is None or mark > best[0]:
            best = (mark, name)
    base, epoch = mark_of(os.path.join(old, "data", "heads", BASE + ".pt"))
    if tell:
        tell("%s: on the dev half written %.1f %%, an answer costs %.2f bits (kept epoch %d)" % (
            BASE, base[0], -base[1], epoch))
    return (best[1] if best else None), bool(best and best[0] > base)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="test", choices=("test", "dev"))
    ap.add_argument("--data", default=os.path.join(HERE, "data"))
    ap.add_argument("--old", default=os.path.join(HERE, "..", "stage151"), help="the folder of stage 151")
    ap.add_argument("--seek", default=os.path.join(HERE, "..", "stage146"), help="the folder of stage 146")
    ap.add_argument("--school", default=os.path.join(HERE, "..", "stage145"), help="the folder of stage 145")
    ap.add_argument("--rules", action="store_true", help="print the lines of the rules for the dev half too (a trial)")
    ap.add_argument("--choose", action="store_true")
    args = ap.parse_args()
    best, better = chosen_of(args.data, args.old, print if args.choose else None)
    if args.choose:
        print(best)
        return
    counts = point146.counts_of(os.path.join(args.seek, "data", "word-counts.npz"))
    readers = ((FIRST, None), (BASE, FIRST)) + tuple((name, FIRST) for name in NEW)

    def folder(name):
        return args.data if name in NEW else os.path.join(args.old, "data")

    head_path = lambda name: os.path.join(folder(name), "heads", name + ".pt")
    ll_path = lambda name, text: os.path.join(folder(name), "ll", "%s.%s.npy" % (name, text))
    kept, weights = {}, {}
    for name, under in readers:
        if os.path.exists(head_path(name)):
            k = torch.load(head_path(name), weights_only=True, map_location="cpu")
            kept[name] = k["epoch"]
            if under is not None:
                assert k["first"] == FIRST + ".pt", "%s was taught on top of %s" % (name, k["first"])
                weights[name] = sum(p.numel() for p in point148.again_of(head_path(name))[0].parameters())
            else:
                weights[name] = sum(p.numel() for p in point146.head_of(head_path(name))[0].parameters())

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
    print("the second readers stand on %s; of the new ones the dev half likes %s most, %s than %s" % (
        FIRST, best, "more" if better else "not more", BASE))
    print("the weights: the cell %d; %s" % (CELL_WEIGHTS, "; ".join("%s %d" % kv for kv in weights.items())))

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
        print("the test of enwik8: %s" % "; ".join("%s %.4f" % kv for kv in plain.items()))

    if args.part != "test" and not args.rules:
        return
    names = [name for name, _ in readers]
    if any(n not in new or n not in old for n in names):
        print("a reader has not read: no rules")
        return
    print("The rules of README (the %s half of the real questions, the taught pages, the test of enwik8)" % args.part)
    base = new[BASE]

    def step(rule, name, words3):
        got = new[name]
        dw, db = got[0] - base[0], base[1] - got[1]
        word = words3[2] if dw >= 4 and db >= 0.30 else words3[0] if dw < 1.5 and db < 0.10 else words3[1]
        print("  %s: %s against %s: written %.1f %% against %.1f %% (%+.1f), the answer costs %.2f bits against %.2f "
              "(%+.2f less), the first choice %.1f %% against %.1f %%: %s" % (
                  rule, name, BASE, got[0], base[0], dw, got[1], base[1], db, got[5], base[5], word))
        return dw, db

    a = step("A", "look-more", ("the look at the question does not lift the second reading", "lifts it weakly",
                                "the look at the question lifts the second reading"))
    b = step("B", "wide-more", ("the width of the second reader does not lift the second reading", "lifts it weakly",
                                "the width of the second reader lifts the second reading"))
    c = step("C", "wide-look", ("the wider reader with the look does not lift the second reading", "lifts it weakly",
                                "the wider reader with the look lifts the second reading"))
    print("     the look and the width apart give %+.1f points and %+.2f bits together, at once %+.1f and %+.2f" % (
        a[0] + b[0], a[1] + b[1], c[0], c[1]))
    step("R", "long-more", ("three times the rounds do not lift the second reading", "lift it weakly",
                            "three times the rounds lift the second reading"))
    top = best if better else BASE
    w, bits = new[top][:2]
    half = ((TUNED[0] + 29.8) / 2, (TUNED[1] + 4.38) / 2)
    word = "caught up with the reference" if w >= TUNED[0] and bits <= TUNED[1] else \
        "closed half of the gap that was left" if w >= half[0] and bits <= half[1] else "the gap stays"
    print("  D: %s (the dev half likes it most) against the reference of stage 149 (GPT-2 small after the school of "
          "stage 145: %.1f %%, %.2f bits; again-more of stage 151: 29.8 %%, 4.38): written %.1f %%, the answer costs "
          "%.2f bits (%+.1f points and %+.2f bits to the reference): %s" % (
              top, TUNED[0], TUNED[1], w, bits, w - TUNED[0], bits - TUNED[1], word))
    if best in plain and BASE in plain:
        d = 100 * (plain[best] / plain[BASE] - 1)
        print("  E: the test of enwik8 with %s %.4f, with %s %.4f (%+.2f %%): %s" % (
            best, plain[best], BASE, plain[BASE], d,
            "costs plain reading" if d >= 0.1 else "helps plain reading" if d <= -0.1 else "costs nothing"))
    else:
        print("  E: the test of enwik8 is not read")
    gaps = {n: (old[n][5] - new[n][5], old[n][0] - new[n][0]) for n in names}
    print("  F: the taught pages against the %s half, the first choice (and written), points: %s" % (
        args.part, "; ".join("%s %+.1f (%+.1f)" % ((n,) + gaps[n]) for n in names)))


if __name__ == "__main__":
    main()
