"""Stage 153: the answers by the rules of README.  The pointer line made again from public files with the library of
the 900 MB of enwik9 (chain153.sh): the ready pointers seek-squad and again-squad, and the ready second reader of
stage 151 on top of its first reading (--ready); the second readers taught by reader153.py on top of a first reading
(readers153.sh: r64-one, r64-all, r256-all); a transformer over bytes of the same weight (bytes153.py); GPT-2 small
taught in all the school texts (tune153.py: the reference of the whole school).  All read the real questions; the
measure is that of stage 146, for GPT-2 that of stage 149.

    python decide153.py --work WORK --first FIRST.pt --choose   # the reader the dev half likes most (the last line)
    python decide153.py --work WORK --first FIRST.pt --seek SEEK.pt --again AGAIN.pt             # the test half
    python decide153.py --work WORK --first FIRST.pt --seek SEEK.pt --again AGAIN.pt --part dev  # the dev half
"""
import argparse
import glob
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
from decide145 import HALF, LENGTHS, LN2, gpt_line, line_of, show  # noqa: E402

NEW = ("r64-one", "r64-all", "r256-all")
CELL_WEIGHTS = 1364441
ON_THE_PROCESSOR = (26.5, 4.46, 1.1323)  # again-squad on the dev half with the library of 900 MB; the cell, bits a byte
# the ready second readers on the dev half: (written, bits) on the processor with the library of 900 MB (None if not
# measured), the same with the library of 8.12 GB, the stage.  shuf5 stands on first5 (stage 168: both taught with
# no hint of the place); it was never read with the library of 8.12 GB
READY_NUMBERS = {
    "shuf5": ((32.1, 4.01), None, 168),
    "again-more": ((30.7, 3.92), (31.5, 3.93), 151),
    "wide-more": ((31.3, 3.95), (32.2, 3.95), 154),
    "five": ((33.3, 3.88), (34.4, 3.88), 155),
}
TUNED = (37.7, 4.24)  # stage 149, the test half: GPT-2 small after the school of stage 145
BEFORE = (24.7, 5.02)  # stage 148, the test half: again-squad with the library of 8.12 GB
CELL_ALONE, CELL_LIBRARY = 1.1773, 1.0926  # stage 124, the test of enwik8: without the library, with 900 MB


def name_of(path):
    name = os.path.basename(path)
    return name[:-3] if name.endswith(".pt") else name


def weights_of(path, first):
    """The weights of a pointer: a first reading (stage 146) or a second reader (stage 148)."""
    module = point146.head_of(path)[0] if first else point148.again_of(path)[0]
    return sum(p.numel() for p in module.parameters())


def chosen_of(work, first, tell=None):
    """The new reader the dev half likes most: more answers written, then a cheaper answer."""
    best = None
    for name in NEW:
        path = os.path.join(work, "heads", first, name + ".pt")
        if not os.path.exists(path):
            continue
        k = torch.load(path, weights_only=True, map_location="cpu")
        mark = (float(np.mean([d[0] for d in k["dev"]])), -float(np.mean([d[1] for d in k["dev"]])))
        if tell:
            tell("%s: on the dev half written %.1f %%, an answer costs %.2f bits (kept epoch %d)" % (
                name, mark[0], -mark[1], k["epoch"]))
        if best is None or mark > best[0]:
            best = (mark, name)
    return best[1] if best else None


def step(more, less, big=(4.0, 0.30), small=(1.5, 0.10)):
    """0: no step, 1: a small one, 2: a step -- by the points of written answers and the bits an answer got cheaper."""
    if more >= big[0] and less >= big[1]:
        return 2
    if more < small[0] and less < small[1]:
        return 0
    return 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--first", required=True, help="the first reading the new readers stand on")
    ap.add_argument("--seek", help="the ready pointer seek-squad")
    ap.add_argument("--again", help="the ready second reader again-squad")
    ap.add_argument("--ready", help="a ready second reader taught on top of --first (stage 151)")
    ap.add_argument("--gpt", help="the answers of GPT-2 small after the whole school (tune153.py); default: "
                                  "WORK/gpt153.jsonl")
    ap.add_argument("--part", default="test", choices=("test", "dev"))
    ap.add_argument("--choose", action="store_true")
    args = ap.parse_args()
    work, first = args.work, name_of(args.first)
    if args.choose:
        print(chosen_of(work, first, print))
        return
    seek, again = name_of(args.seek), name_of(args.again)
    best = chosen_of(work, first)
    ll = lambda name, text: os.path.join(work, "ll", "%s.%s.npy" % (name, text))
    new = lambda name: os.path.join(work, "heads", first, name + ".pt")
    # a reader: its label, where its reading of a text is kept, its pointer, the first reading under it
    readers = [(seek, lambda t: ll(seek, t), args.seek, None)]
    if first != seek:
        readers.append((first, lambda t: ll(first, t), args.first, None))
    readers.append((again, lambda t: ll(again, t), args.again, args.seek))
    ready = name_of(args.ready) if args.ready else None
    if ready:
        readers.append((ready, lambda t: ll(ready, t), args.ready, args.first))
    for name in NEW:
        readers.append((name, lambda t, name=name: ll(first + "." + name, t), new(name), args.first))
    readers.append(("the transformer of the same weight", lambda t: ll("bytes", t), None, None))
    readers = [r for r in readers if os.path.exists(r[1]("squad-valid"))]

    counts = point146.counts_of(os.path.join(work, "word-counts.npz"))
    points = states144.load(os.path.join(work, "states", "squad-valid"))
    words = point146.Words(points, counts)
    with open(os.path.join(work, "school", "school-probes.jsonl")) as fh:
        rows = [p for p in map(json.loads, fh) if p["split"] == "valid"]
    for p in rows:
        p["words"] = len(p["obj"].split())

    def measure(part):
        """For every reader: (written, bits, the middle answer, >0.1, >0.5, the first choice or None)."""
        probes = [p for p in rows if p["part"] == part]
        every = [(p["uuid"], p["cond"]) for p in probes]
        wordy = [(p["uuid"], p["cond"]) for p in probes if point146.IS_WORD[p["obj"].encode()[0]]]
        got, sums = {"the cell alone": line_of(decide144.sums_of(points.ll, probes), every) + (None,)}, {}
        for label, where, head, under in readers:
            sums[label] = decide144.sums_of(np.load(where("squad-valid")), probes)
            seen = None
            if head is not None and under is None:
                seen = point146.look(point146.head_of(head)[0], points, words, probes)
            elif head is not None:
                reader, k = point148.again_of(head)
                seen = point148.look(point146.head_of(under)[0], reader, points, words, probes, k["tau"])[1]
            choice = None if seen is None else 100 * float(np.mean([seen[k][2] for k in wordy]))
            got[label] = line_of(sums[label], every) + (choice,)
        return probes, got, sums, len(wordy)

    probes, got, sums, wordy = measure(args.part)
    gpt_path = args.gpt or os.path.join(work, "gpt153.jsonl")
    gpt = {}
    if os.path.exists(gpt_path):
        with open(gpt_path) as fh:
            gpt = {(r["uuid"], "squad"): r for r in map(json.loads, fh)}
    whole = "GPT-2 small after the whole school"
    gpt_all = bool(gpt) and all((p["uuid"], p["cond"]) in gpt for p in probes)
    sizes = sorted(glob.glob(os.path.join(work, "tables", "size-*", "bytes.txt")))
    print("the library is %s bytes of enwik9; the new readers stand on %s%s" % (
        open(sizes[-1]).read().strip() if sizes else "?", first, "; the dev half likes %s most" % best if best else ""))
    print("real questions, the %s half: %d answers of %d pages" % (args.part, len(probes), sum(p["nth"] == 0 for p in probes)))
    for label, line in got.items():
        text = show(label, line[:5])
        if line[5] is not None:
            text += "; the first choice is the first word of the answer at %5.1f %% (of %d)" % (line[5], wordy)
        print(text)
    if gpt_all:
        print(gpt_line(whole, gpt, [(p["uuid"], p["cond"]) for p in probes]))
    elif gpt:
        print("    %s has read %d of the answers of this half: not shown" % (
            whole, sum((p["uuid"], p["cond"]) in gpt for p in probes)))
    for what, pick in LENGTHS:
        ks = [(p["uuid"], p["cond"]) for p in probes if pick(p["words"])]
        print("  answers of %s (%d)" % (what, len(ks)))
        for label in sums:
            print(show(label, line_of(sums[label], ks)))
        if gpt_all:
            print(gpt_line(whole, gpt, ks))

    print("the weights: the cell %d; %s" % (CELL_WEIGHTS, "; ".join(
        "%s %d" % (label, weights_of(head, under is None)) for label, _, head, under in readers if head is not None)))
    note_path = os.path.join(work, "bytes", "bytes.json")
    note = json.load(open(note_path)) if os.path.exists(note_path) else None
    if note:
        print("the transformer of the same weight: %d weights (%d layers, width %d, a context of %d bytes), %.2f "
              "passes over the 90 MB of enwik8 (valid on the way: %s), the school kept pass %d of %d" % (
                  note["weights"], note["shape"]["layers"], note["shape"]["dim"], note["shape"]["ctx"],
                  note["shape"]["passes"], " ".join("%.4f" % v for v in note.get("valid", [])), note.get("kept", 0),
                  len(note.get("school", []))))
    if args.part != "test":
        return

    print("The rules of README (the test half of the real questions, the test of enwik8)")
    _, dev, _, _ = measure("dev")
    if again in dev:
        w, b = dev[again][:2]
        ok = abs(w - ON_THE_PROCESSOR[0]) <= 0.5 and abs(b - ON_THE_PROCESSOR[1]) <= 0.03 \
            and abs(points.bits - ON_THE_PROCESSOR[2]) <= 0.0010
        print("  A: the ready pointers on the dev half with this library: written %.1f %% (%.1f on the processor "
              "with 900 MB), the answer costs %.2f bits (%.2f), the cell reads the text at %.4f bits a byte (%.4f): %s"
              % ((w, ON_THE_PROCESSOR[0], b, ON_THE_PROCESSOR[1], points.bits, ON_THE_PROCESSOR[2],
                  "repeated" if ok else "not repeated")))
    else:
        print("  A: the ready pointers have not read the questions")
    if ready in dev:
        w, b = dev[ready][:2]
        seen, big, stage = READY_NUMBERS.get(ready, (None, None, None))
        if seen:
            ok = abs(w - seen[0]) <= 0.5 and abs(b - seen[1]) <= 0.03
            word = "(%.1f and %.2f on the processor with 900 MB): %s" % (seen + ("repeated" if ok else "not repeated",))
        else:
            word = "(no number of the processor with 900 MB yet)"
        print("  A: the ready device%s (%s on top of %s) on the dev half with this library: written %.1f %%, "
              "the answer costs %.2f bits; %s %s" % (
                  " of stage %d" % stage if stage else "", ready, first, w, b,
                  "with the library of 8.12 GB %.1f %% and %.2f" % big if big else "no number with the library of "
                  "8.12 GB", word))

    def against(rule, a, b, words3):
        if a not in got or b not in got:
            print("  %s: %s or %s has not read the questions" % (rule, a, b))
            return
        more, less = got[a][0] - got[b][0], got[b][1] - got[a][1]
        print("  %s: %s against %s: written %.1f %% against %.1f %% (%+.1f), the answer costs %.2f bits against %.2f "
              "(%+.2f less): %s" % (rule, a, b, got[a][0], got[b][0], more, got[a][1], got[b][1], less,
                                    words3[step(more, less)]))

    against("B1", "r64-all", "r64-one", ("the whole school does not lift the second reading",
                                           "the whole school lifts the second reading a little",
                                           "the whole school lifts the second reading"))
    against("B2", "r256-all", "r64-all", ("the width of the second reader does not decide",
                                            "the width of the second reader decides a little",
                                            "the width of the second reader decides"))
    if best in got:
        w, b = got[best][:2]
        half = ((TUNED[0] + BEFORE[0]) / 2, (TUNED[1] + BEFORE[1]) / 2)
        word = "caught up with the reference" if w >= TUNED[0] and b <= TUNED[1] else \
            "closed half of the gap" if w >= half[0] and b <= half[1] else "the gap stays"
        print("  B3: %s against the reference of stage 149 (GPT-2 small after the school of stage 145: %.1f %%, %.2f "
              "bits; again-squad of stage 148: %.1f %%, %.2f): written %.1f %%, the answer costs %.2f bits: %s" % (
                  best, TUNED[0], TUNED[1], BEFORE[0], BEFORE[1], w, b, word))
        if gpt_all:
            ks = [(p["uuid"], p["cond"]) for p in probes]
            tw = 100 * float(np.mean([gpt[k]["least"] > HALF for k in ks]))
            tb = -float(np.mean([gpt[k]["sum"] for k in ks])) / LN2
            word = "reads better than the reference of the whole school" if w > tw and b < tb else \
                "reads worse than the reference of the whole school" if w <= tw and b >= tb else "mixed"
            print("  B4: %s against GPT-2 small after the whole school (every token more than a half %.1f %%, the "
                  "answer costs %.2f bits; after the school of stage 145 alone %.1f %% and %.2f): written %.1f %% "
                  "(%+.1f), the answer costs %.2f bits (%+.2f): %s" % (
                      best, tw, tb, TUNED[0], TUNED[1], w, w - tw, b, b - tb, word))
        else:
            print("  B4: GPT-2 small after the whole school has not read the questions")
        mine = CELL_WEIGHTS + weights_of(args.first, True) + weights_of(new(best), False)
        other = "the transformer of the same weight"
        if other in got and note:
            more, less = w - got[other][0], got[other][1] - b
            word = "at the same weight the device with a memory and a search reads questions much better" \
                if more >= 10.0 and less >= 0.50 else "not better" if more < 2.0 else "a little better"
            print("  C1: %s (%d weights with the cell and the first reading) against the transformer (%d weights): "
                  "written %.1f %% against %.1f %% (%+.1f), the answer costs %.2f bits against %.2f (%+.2f less): %s"
                  % (best, mine, note["weights"], w, got[other][0], more, b, got[other][1], less, word))
        else:
            print("  C1: the transformer of the same weight has not read the questions")
    else:
        print("  B3, C1: no new reader has read the questions")
    if note and "test_before" in note:
        t = note["test_before"]
        word = "at the same weight the cell with its memory reads text much better" if t >= 1.10 * CELL_ALONE else \
            "the weights of the transformer read text better" if t < CELL_ALONE else "close"
        print("  C2: the test of enwik8: the transformer %.4f bits a byte before the school (%s after), the cell "
              "without the library %.4f, with the library of 900 MB %.4f (outside the rules of enwik8): %+.1f %% to "
              "the cell without the library: %s" % (
                  t, "%.4f" % note["test_after"] if "test_after" in note else "not read", CELL_ALONE, CELL_LIBRARY,
                  100 * (t / CELL_ALONE - 1), word))
    else:
        print("  C2: the transformer of the same weight has not read the test of enwik8")
    one, two = ll(first, "enwik8-test"), ll("%s.%s" % (first, best), "enwik8-test")
    if best and os.path.exists(one) and os.path.exists(two):
        a = -np.load(one).astype(np.float64).mean() / LN2
        b = -np.load(two).astype(np.float64).mean() / LN2
        print("  D: the test of enwik8 with %s %.4f, with the first reading %s alone %.4f (%+.2f %%): the second "
              "reading %s plain reading" % (best, b, first, a, 100 * (b / a - 1),
                                            "costs" if b / a - 1 >= 0.001 else "does not cost"))
    else:
        print("  D: the test of enwik8 is not read")


if __name__ == "__main__":
    main()
