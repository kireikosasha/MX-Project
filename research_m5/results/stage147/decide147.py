"""Stage 147: the answers by the rules of README.  One pointer form on readers of several widths: how many real
questions each reads.

    python decide147.py            # the test half of the real questions
    python decide147.py --part dev # the half an epoch was chosen by (no rules)
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
for stage in ("stage146", "stage145", "stage144"):
    sys.path.insert(0, os.path.join(HERE, "..", stage))
import decide144  # noqa: E402
import point146  # noqa: E402
import states144  # noqa: E402
from decide145 import LENGTHS, LN2, line_of  # noqa: E402

LADDER = (("dm-64", "../stage125/data/models/enwik8__dev-dm-64-e11-foreign.keep"),
          ("dm-128", "../stage125/data/models/enwik8__dev-dm-128-e11-foreign.keep"),
          ("dm-256", "../stage123/data/models/enwik8__dev-dm-256-e11-foreign.keep"),
          ("dm-256-seed1", "../stage123/data/models/enwik8__dev-dm-256-e11-foreign-seed1.keep"))
MAIN = ("dm-256, 33 epochs", "../stage124/data/models/enwik8__rotate124-foreign-s256-depth2-dm-256-e33.keep")


def weights_of(path):
    k = torch.load(os.path.join(HERE, path), weights_only=True, map_location="cpu")
    return sum(v.numel() for v in k["model"].values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="test", choices=("test", "dev"))
    ap.add_argument("--data", default=os.path.join(HERE, "data"))
    ap.add_argument("--school", default=os.path.join(HERE, "..", "stage145"), help="the folder of stage 145")
    ap.add_argument("--seek", default=os.path.join(HERE, "..", "stage146"), help="the folder of stage 146")
    ap.add_argument("--rules", action="store_true", help="print the lines of the rules for the dev half too (a trial)")
    args = ap.parse_args()
    counts = point146.counts_of(os.path.join(args.seek, "data", "word-counts.npz"))
    with open(os.path.join(args.school, "data", "school-probes.jsonl")) as fh:
        probes = [p for p in map(json.loads, fh) if p["split"] == "valid" and p["part"] == args.part]
    for p in probes:
        p["words"] = len(p["obj"].split())
    every = [(p["uuid"], p["cond"]) for p in probes]
    rungs = [(name, keep, os.path.join(args.data, "states", name + "-squad-valid"),
              os.path.join(args.data, "ll", name + ".squad-valid.npy"), os.path.join(args.data, "heads", name + ".pt"))
             for name, keep in LADDER]
    rungs.append((MAIN[0], MAIN[1], os.path.join(args.school, "data", "states", "squad-valid"),
                  os.path.join(args.seek, "data", "ll", "seek-squad.squad-valid.npy"),
                  os.path.join(args.seek, "data", "heads", "seek-squad.pt")))
    print("the ladder of readers, real questions, the %s half: %d answers of %d pages" % (
        args.part, len(probes), sum(p["nth"] == 0 for p in probes)))
    got, words = {}, None
    for name, keep, states, ll, head_path in rungs:
        if not (os.path.exists(ll) and os.path.exists(os.path.join(states, "done"))):
            print("    %-18s is not there" % name)
            continue
        points = states144.load(states)
        words = words or point146.Words(points, counts)
        head, k = point146.head_of(head_path)
        with_pointer = decide144.sums_of(np.load(ll), probes)
        alone = line_of(decide144.sums_of(points.ll, probes), every)
        line = line_of(with_pointer, every)
        wordy = [key for p, key in zip(probes, every) if point146.IS_WORD[p["obj"].encode()[0]]]
        seen = point146.look(head, points, words, probes)
        first = 100 * float(np.mean([seen[key][2] for key in wordy]))
        by_length = [line_of(with_pointer, [key for p, key in zip(probes, every) if pick(p["words"])])[0]
                     for _, pick in LENGTHS]
        got[name] = dict(written=line[0], bits=line[1], first=first)
        print("    %-18s %7d weights, the text %.4f bits a byte, alone an answer costs %5.2f bits; the pointer (%d "
              "weights, epoch %d): written %5.1f %%, an answer costs %5.2f bits, more than a half %5.1f %%, the first "
              "choice is the first word of the answer at %5.1f %%; written by length: %.1f %% of one word, %.1f %% of "
              "two or three, %.1f %% of more" % (
                  name, weights_of(keep), points.bits, alone[1], sum(p.numel() for p in head.parameters()), k["epoch"],
                  line[0], line[1], line[4], first, by_length[0], by_length[1], by_length[2]))
    if args.part != "test" and not args.rules:
        return
    if not all(name in got for name, _ in LADDER) or MAIN[0] not in got:
        print("The rules are not applied: a rung is missing")
        return

    def verdict(dw, db, yes, no, some):
        if dw >= 3 and db >= 0.5:
            return yes
        return no if abs(dw) < 1.5 and abs(db) < 0.2 else some

    print("The rules of README (the %s half of the real questions)" % args.part)
    narrow, a, b, main_ = got["dm-64"], got["dm-256"], got["dm-256-seed1"], got[MAIN[0]]
    wide = {key: (a[key] + b[key]) / 2 for key in a}
    dw, db = wide["written"] - narrow["written"], narrow["bits"] - wide["bits"]
    print("  A: dm-64 -> dm-256 (the mean of two seeds): written %.1f %% -> %.1f %% (%+.1f), an answer %.2f -> %.2f bits "
          "(%.2f less), the first choice %.1f %% -> %.1f %%; dm-128: %.1f %%, %.2f bits: %s" % (
              narrow["written"], wide["written"], dw, narrow["bits"], wide["bits"], db, narrow["first"], wide["first"],
              got["dm-128"]["written"], got["dm-128"]["bits"],
              verdict(dw, db, "the width of the reader decides", "the width does not decide", "the width decides a little")))
    sw, sb = abs(a["written"] - b["written"]), abs(a["bits"] - b["bits"])
    print("  B: the two seeds of dm-256 differ by %.1f points and %.2f bits: the difference of A is %s" % (
        sw, sb, "beyond the seeds" if abs(dw) > 2 * sw and abs(db) > 2 * sb else "within the seeds"))
    tw, tb = main_["written"] - wide["written"], wide["bits"] - main_["bits"]
    print("  C: dm-256 taught 11 epochs -> 33 epochs (the cell of the main line): written %.1f %% -> %.1f %% (%+.1f), "
          "an answer %.2f -> %.2f bits (%.2f less): %s" % (
              wide["written"], main_["written"], tw, wide["bits"], main_["bits"], tb,
              verdict(tw, tb, "a reader taught longer reads better", "the length of teaching does not decide",
                      "the length of teaching decides a little")))
    print("  D: a doubling of the width gives %+.1f points and %.2f bits; if the line held for three more doublings "
          "(dm-2048), the cell of the main line would write %.1f %% and pay %.2f bits (a guess for the graphics card, "
          "not a result)" % (dw / 2, db / 2, main_["written"] + 1.5 * dw, main_["bits"] - 1.5 * db))


if __name__ == "__main__":
    main()
