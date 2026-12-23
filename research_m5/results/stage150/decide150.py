"""Stage 150: the answers by the rules of README.  The pointer of stage 146 taught on an eighth, a quarter and a half
of the school of real questions (teach150.py) and on the whole of it (seek-squad of stage 146), every one by the same
number of steps; all read the same real questions.

    python decide150.py            # the test half of the real questions
    python decide150.py --part dev # the same table for the half a round was chosen by (no rules)
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage146"))
sys.path.insert(0, os.path.join(HERE, "..", "stage145"))
sys.path.insert(0, os.path.join(HERE, "..", "stage144"))
import decide144  # noqa: E402
import point146  # noqa: E402
import states144  # noqa: E402
import teach150  # noqa: E402
from decide145 import LENGTHS, line_of, show  # noqa: E402

SHARES = (("eighth", 0.125), ("quarter", 0.25), ("half", 0.5), ("whole", 1.0))
BATCH = 512
PARAGRAPHS = 18433  # the paragraphs of the training set of SQuAD the school is taken from (stage145/logs/text145.log)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="test", choices=("test", "dev"))
    ap.add_argument("--data", default=os.path.join(HERE, "data"))
    ap.add_argument("--seek", default=os.path.join(HERE, "..", "stage146"), help="the folder of stage 146")
    ap.add_argument("--school", default=os.path.join(HERE, "..", "stage145"), help="the folder of stage 145")
    ap.add_argument("--rules", action="store_true", help="print the lines of the rules for the dev half too (a trial)")
    args = ap.parse_args()
    counts = point146.counts_of(os.path.join(args.seek, "data", "word-counts.npz"))
    with open(os.path.join(args.school, "data", "school-probes.jsonl")) as fh:
        rows = list(map(json.loads, fh))
    probes = [p for p in rows if p["split"] == "valid" and p["part"] == args.part]
    taught = [p for p in rows if p["split"] == "test"]
    for p in probes:
        p["words"] = len(p["obj"].split())

    # the schools: which answers stand in the blocks each one is taught on
    at = states144.load(os.path.join(args.school, "data", "states", "squad-school")).at
    blocks = [(0, int(b)) for b in np.arange(0, len(at) - BATCH + 1, BATCH)]
    where = {int(a): i for i, a in enumerate(at)}
    block_of = [where[p["at"]] // BATCH for p in taught if p["at"] in where]
    pages = sum(p["nth"] == 0 for p in taught)
    school = {}
    for name, share in SHARES:
        mine = {b // BATCH for _, b in teach150.chosen(blocks, share)}
        school[name] = (len(mine), sum(b in mine for b in block_of))
    print("the school of real questions: %d pages, %d answers, %d blocks of %d points" % (
        pages, len(taught), len(blocks), BATCH))

    points = states144.load(os.path.join(args.school, "data", "states", "squad-valid"))
    words = point146.Words(points, counts)
    every = [(p["uuid"], p["cond"]) for p in probes]
    wordy = [(p["uuid"], p["cond"]) for p in probes if point146.IS_WORD[p["obj"].encode()[0]]]
    print("real questions, the %s half: %d answers of %d pages" % (args.part, len(probes), sum(p["nth"] == 0 for p in probes)))
    print(show("the cell alone", line_of(decide144.sums_of(points.ll, probes), every)))
    table, readers = {}, []
    for name, share in SHARES:
        folder = os.path.join(args.seek, "data") if name == "whole" else args.data
        stem = "seek-squad" if name == "whole" else name
        path = os.path.join(folder, "ll", "%s.squad-valid.npy" % stem)
        if not os.path.exists(path):
            continue
        head, kept = point146.head_of(os.path.join(folder, "heads", stem + ".pt"))
        sums = decide144.sums_of(np.load(path), probes)
        seen = point146.look(head, points, words, probes)
        got = line_of(sums, every)
        first = 100 * float(np.mean([seen[k][2] for k in wordy]))
        table[name] = got + (first,)
        readers.append((name, sums))
        print(show("%s (%d blocks, %d answers)" % (name, school[name][0], school[name][1]), got)
              + "; the first choice is the first word of the answer at %5.1f %%; kept round %d of 6" % (first, kept["epoch"]))
    for what, pick in LENGTHS:
        ks = [(p["uuid"], p["cond"]) for p in probes if pick(p["words"])]
        print("  answers of %s (%d)" % (what, len(ks)))
        for name, sums in readers:
            print(show(name, line_of(sums, ks)))
    if args.part != "test" and not args.rules:
        return
    if any(name not in table for name, _ in SHARES):
        print("a pointer is not read: no rules")
        return

    print("The rules of README (the %s half of the real questions)" % args.part)
    e, q, h, w = (table[name] for name, _ in SHARES)
    dw, db = w[0] - h[0], h[1] - w[1]
    print("  A: the last doubling of the school (a half -> the whole): written %.1f %% -> %.1f %% (%+.1f), the answer "
          "costs %.2f -> %.2f bits (%.2f less): %s" % (
              h[0], w[0], dw, h[1], w[1], db,
              "the school still feeds" if dw >= 2 and db >= 0.15 else
              "the school is full" if dw < 1 and db < 0.05 else "the school feeds weakly"))
    steps = (e[1] - q[1], q[1] - h[1], h[1] - w[1])
    early = (steps[0] + steps[1]) / 2
    print("  B: bits an answer less for a doubling: %.2f (an eighth -> a quarter), %.2f (a quarter -> a half), %.2f "
          "(a half -> the whole); written: %+.1f, %+.1f, %+.1f; the last against the mean of the first two (%.2f): %s" % (
              steps + (q[0] - e[0], h[0] - q[0], w[0] - h[0], early,
                       "no law" if early <= 0 else "the law is straight" if steps[2] >= 0.75 * early else "the law bends")))
    more = math.log2(PARAGRAPHS / pages)
    print("  C: the whole training set of SQuAD is %.1f such schools (%.2f doublings): by the last doubling the answer "
          "would cost %.2f bits and %.1f %% would be written; by the mean of the three %.2f bits and %.1f %%" % (
              PARAGRAPHS / pages, more, w[1] - more * steps[2], w[0] + more * dw,
              w[1] - more * sum(steps) / 3, w[0] + more * (w[0] - e[0]) / 3))
    print("  D: the first choice is the first word of the answer: %.1f %%, %.1f %%, %.1f %%, %.1f %%" % (e[5], q[5], h[5], w[5]))


if __name__ == "__main__":
    main()
