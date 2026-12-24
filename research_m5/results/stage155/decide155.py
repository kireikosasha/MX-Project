"""Stage 155: the answers by the rules of README.  The first reading of stage 151 taught by six rounds instead of three
(whole-6: stage150/teach150.py, unchanged); on top of the first reading the dev half likes more (whole-3 or whole-6)
the second reader in the form the dev half liked most in stage 154, taught by reader155.py in all five school texts
(five) and, if the first reading is the new one, in the three texts of stage 154 (three).  All read the real
questions and the taught pages of the school of stage 145; the device the dev half likes most reads the test of
enwik8.

    python decide155.py --first    # which first reading the dev half likes more (the last line is its name)
    python decide155.py --form     # the form of the second reader: the last line is NAME HIDDEN ATTEND EPOCHS
    python decide155.py --choose   # which second reader of this stage the dev half likes most (the last line)
    python decide155.py            # the test half of the real questions
    python decide155.py --part dev # the same table for the half an epoch was chosen by (no rules)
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

OLD_FIRST, NEW_FIRST = "whole-3", "whole-6"
BASE = "again-more"  # stage 151: the second reader on whole-3, three school texts
FORMS = ("look-more", "wide-more", "wide-look", "long-more")  # stage 154, on whole-3, the same three texts
ROUNDS = {"long-more": 18}  # the rounds of a form (the others: 6)
MINE = ("three", "five")
TUNED = (37.7, 4.24)  # stage 149, the test half: GPT-2 small after the school of stage 145
BASE_TEST = (29.8, 4.38)  # stage 151, the test half: again-more
CELL_WEIGHTS = 1364441


def mark_of(path):
    """What the dev half says of a kept pointer: (written, minus bits) and the kept round."""
    k = torch.load(path, weights_only=True, map_location="cpu")
    written = [d["written"] if isinstance(d, dict) else d[0] for d in k["dev"]]  # a first reading keeps names
    bits = [d["bits"] if isinstance(d, dict) else d[1] for d in k["dev"]]
    return (float(np.mean(written)), -float(np.mean(bits))), k["epoch"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="test", choices=("test", "dev"))
    ap.add_argument("--data", default=os.path.join(HERE, "data"))
    ap.add_argument("--forms", default=os.path.join(HERE, "..", "stage154", "data"), help="the data of stage 154")
    ap.add_argument("--old", default=os.path.join(HERE, "..", "stage151"), help="the folder of stage 151")
    ap.add_argument("--seek", default=os.path.join(HERE, "..", "stage146"), help="the folder of stage 146")
    ap.add_argument("--school", default=os.path.join(HERE, "..", "stage145"), help="the folder of stage 145")
    ap.add_argument("--force-first", help="a trial: take this first reading whatever the dev half says")
    ap.add_argument("--rules", action="store_true", help="print the lines of the rules for the dev half too (a trial)")
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--form", action="store_true")
    ap.add_argument("--choose", action="store_true")
    args = ap.parse_args()
    old = os.path.join(args.old, "data")

    def folder(name):
        return args.data if name in MINE + (NEW_FIRST,) else args.forms if name in FORMS else old

    head_path = lambda name: os.path.join(folder(name), "heads", name + ".pt")
    ll_path = lambda name, text: os.path.join(folder(name), "ll", "%s.%s.npy" % (name, text))

    def liked(names, tell=None):
        """The pointer of names the dev half likes most (more answers written, then a cheaper answer)."""
        best = None
        for name in names:
            if not os.path.exists(head_path(name)):
                continue
            mark, epoch = mark_of(head_path(name))
            if tell:
                tell("%s: on the dev half written %.1f %%, an answer costs %.2f bits (kept round %d)" % (
                    name, mark[0], -mark[1], epoch))
            if best is None or mark > best[0]:
                best = (mark, name)
        return best

    if args.first:  # the new first reading only if the dev half likes it more
        got = liked((OLD_FIRST, NEW_FIRST), print)
        print(args.force_first or got[1])
        return
    if args.form:  # a form of stage 154 only if the dev half likes it more than the form of stage 151
        got = liked((BASE,) + FORMS, print)
        shape = torch.load(head_path(got[1]), weights_only=True, map_location="cpu")["shape"]
        assert shape["raw"] and shape["layers"] == 1 and shape["width"] == 48, shape
        print("%s %d %d %d" % (got[1], shape["hidden"], shape["attend"], ROUNDS.get(got[1], 6)))
        return
    mine = liked(MINE, print if args.choose else None)
    if args.choose:
        print(mine[1] if mine else None)
        return

    # what stands on what: a second reader names its first reading; the control of the whole school is the reader of
    # the same form in three texts on the same first reading
    under = {}
    for name in (BASE,) + FORMS + MINE:
        if os.path.exists(head_path(name)):
            under[name] = torch.load(head_path(name), weights_only=True, map_location="cpu")["first"][:-3]
    first = under.get("five")
    form = liked((BASE,) + FORMS)[1]
    control = "three" if "three" in under else form if first == OLD_FIRST else None
    readers = [(OLD_FIRST, None), (BASE, OLD_FIRST)]
    if form != BASE:
        readers.append((form, OLD_FIRST))
    readers.append((NEW_FIRST, None))
    readers += [(name, under[name]) for name in MINE if name in under]
    counts = point146.counts_of(os.path.join(args.seek, "data", "word-counts.npz"))
    kept, weights = {}, {}
    for name, below in readers:
        if os.path.exists(head_path(name)):
            k = torch.load(head_path(name), weights_only=True, map_location="cpu")
            kept[name] = k["epoch"]
            if below is not None:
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
        for name, below in readers:
            if not (os.path.exists(ll_path(name, text)) and os.path.exists(head_path(name))):
                continue
            sums[name] = decide144.sums_of(np.load(ll_path(name, text)), probes)
            if below is None:
                seen = point146.look(point146.head_of(head_path(name))[0], points, words, probes)
            else:
                reader, k = point148.again_of(head_path(name))
                seen = point148.look(point146.head_of(head_path(below))[0], reader, points, words, probes, k["tau"])[1]
            rows[name] = line_of(sums[name], every) + (100 * float(np.mean([seen[k][2] for k in wordy])),)
        return rows, sums, len(wordy)

    def tell(rows, wordy):
        for label, got in rows.items():
            line = show(label, got[:5])
            if got[5] is not None:
                line += "; the first choice is the first word of the answer at %5.1f %% (of %d)" % (got[5], wordy)
            if label in kept:
                line += "; kept round %d" % kept[label]
            if label in under:
                line += "; on top of %s" % under[label]
            print(line)

    with open(os.path.join(args.school, "data", "school-probes.jsonl")) as fh:
        rows = list(map(json.loads, fh))
    probes = [p for p in rows if p["split"] == "valid" and p["part"] == args.part]
    taught = [p for p in rows if p["split"] == "test"]
    for p in probes:
        p["words"] = len(p["obj"].split())
    base_mark = mark_of(head_path(BASE))[0]
    better = bool(mine and mine[0] > base_mark)
    top = mine[1] if better else BASE
    print("the first reading under the new second readers is %s; their form is that of %s; of them the dev half likes "
          "%s most, %s than %s; the control of the whole school is %s" % (
              first, form, mine[1] if mine else None, "more" if better else "not more", BASE, control))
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

    seen, _, wordy = measure("squad-school", taught)
    print("the taught pages of the school of stage 145: %d answers of %d pages" % (len(taught), sum(p["nth"] == 0 for p in taught)))
    tell(seen, wordy)

    plain = {}
    for name, _ in readers:
        if os.path.exists(ll_path(name, "enwik8-test")):
            plain[name] = -np.load(ll_path(name, "enwik8-test")).astype(np.float64).mean() / LN2
    if plain:
        print("the test of enwik8: %s" % "; ".join("%s %.4f" % kv for kv in plain.items()))

    if args.part != "test" and not args.rules:
        return
    print("The rules of README (the %s half of the real questions, the taught pages, the test of enwik8)" % args.part)

    def step(rule, name, base, words3):
        if name not in new or base not in new:
            print("  %s: %s or %s has not read the questions" % (rule, name, base))
            return
        got, was = new[name], new[base]
        dw, db = got[0] - was[0], was[1] - got[1]
        word = words3[2] if dw >= 4 and db >= 0.30 else words3[0] if dw < 1.5 and db < 0.10 else words3[1]
        print("  %s: %s against %s: written %.1f %% against %.1f %% (%+.1f), the answer costs %.2f bits against %.2f "
              "(%+.2f less), the first choice %.1f %% against %.1f %%: %s" % (
                  rule, name, base, got[0], was[0], dw, got[1], was[1], db, got[5], was[5], word))

    step("A", NEW_FIRST, OLD_FIRST, ("more rounds do not feed the first reading", "more rounds feed it weakly",
                                     "more rounds feed the first reading"))
    if control is None:
        print("  B: there is no reader of the same form in three texts on %s" % first)
    else:
        step("B", "five", control, ("the whole school does not lift the second reading", "lifts it weakly",
                                    "the whole school lifts the second reading"))
    if better:
        step("C", top, BASE, ("the stage does not lift the device", "lifts it weakly", "the stage lifts the device"))
    else:
        print("  C: the dev half likes no second reader of this stage more than %s" % BASE)
    if top in new:
        w, bits = new[top][:2]
        half = ((TUNED[0] + BASE_TEST[0]) / 2, (TUNED[1] + BASE_TEST[1]) / 2)
        word = "caught up with the reference" if w >= TUNED[0] and bits <= TUNED[1] else \
            "closed half of the gap that was left" if w >= half[0] and bits <= half[1] else "the gap stays"
        print("  D: %s (the dev half likes it most) against the reference of stage 149 (GPT-2 small after the school "
              "of stage 145: %.1f %%, %.2f bits; again-more of stage 151: %.1f %%, %.2f): written %.1f %%, the answer "
              "costs %.2f bits (%+.1f points and %+.2f bits to the reference): %s" % (
                  top, TUNED[0], TUNED[1], BASE_TEST[0], BASE_TEST[1], w, bits, w - TUNED[0], bits - TUNED[1], word))
    else:
        print("  D: %s has not read the questions" % top)
    if better and top in plain and BASE in plain:
        d = 100 * (plain[top] / plain[BASE] - 1)
        print("  E: the test of enwik8 with %s %.4f, with %s %.4f (%+.2f %%): %s" % (
            top, plain[top], BASE, plain[BASE], d,
            "costs plain reading" if d >= 0.1 else "helps plain reading" if d <= -0.1 else "costs nothing"))
    else:
        print("  E: the test of enwik8 is not read by a new device")
    names = [name for name, _ in readers if name in new and name in seen]
    gaps = {n: (seen[n][5] - new[n][5], seen[n][0] - new[n][0]) for n in names}
    print("  F: the taught pages against the %s half, the first choice (and written), points: %s" % (
        args.part, "; ".join("%s %+.1f (%+.1f)" % ((n,) + gaps[n]) for n in names)))


if __name__ == "__main__":
    main()
