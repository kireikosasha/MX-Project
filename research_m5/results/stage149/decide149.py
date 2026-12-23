"""Stage 149: the answers by the rules of README.  GPT-2 small that went to the school of real questions (tune149.py)
next to GPT-2 that did not (stage 145) and to the pointers of stages 145, 146 and, if it ran, 148 -- on the same
answers.  The pointer it is compared with is chosen by the dev half: the most answers written, then the fewest bits.

    python decide149.py            # the test half and the rules
    python decide149.py --part dev # the same table for the dev half (no rules)
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage145"))
sys.path.insert(0, os.path.join(HERE, "..", "stage144"))
import decide144  # noqa: E402
from decide145 import HALF, LENGTHS, LN2, gpt_line, line_of, show  # noqa: E402

# the weights that are taught: the cell 1,364,441; the pointers as their logs say
POINTERS = (("stage 145 squad", "stage145", "squad"), ("stage 145 both", "stage145", "both"),
            ("stage 146 seek-squad", "stage146", "seek-squad"), ("stage 146 seek-both", "stage146", "seek-both"),
            ("stage 148 again-squad", "stage148", "again-squad"), ("stage 148 again-both", "stage148", "again-both"))


def gpt_numbers(rows, ks):
    whole = np.array([rows[k]["sum"] for k in ks])
    return (100 * float(np.mean([rows[k]["least"] > HALF for k in ks])), -float(whole.mean()) / LN2,
            100 * float((whole > HALF).mean()), 100 * float(np.mean([rows[k]["greedy"] for k in ks])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="test", choices=("test", "dev"))
    ap.add_argument("--data", default=os.path.join(HERE, "data"))
    ap.add_argument("--results", default=os.path.join(HERE, ".."), help="the folder with the stages")
    args = ap.parse_args()
    school = os.path.join(args.results, "stage145")
    with open(os.path.join(school, "data", "school-probes.jsonl")) as fh:
        both = [p for p in map(json.loads, fh) if p["split"] == "valid"]
    for p in both:
        p["words"] = len(p["obj"].split())
    probes = [p for p in both if p["part"] == args.part]
    dev = [p for p in both if p["part"] == "dev"]
    every = [(p["uuid"], p["cond"]) for p in probes]
    dev_keys = [(p["uuid"], p["cond"]) for p in dev]

    readers = []
    path = os.path.join(school, "data", "states", "squad-valid", "ll.npy")
    if os.path.exists(path):
        readers.append(("the cell alone", decide144.sums_of(np.load(path), both)))
    mine = []
    for label, stage, name in POINTERS:
        path = os.path.join(args.results, stage, "data", "ll", "%s.squad-valid.npy" % name)
        if os.path.exists(path):
            sums = decide144.sums_of(np.load(path), both)
            readers.append((label, sums))
            got = line_of(sums, dev_keys)
            mine.append((-got[0], got[1], label, sums))
    gpt = []
    for label, path in (("gpt2", os.path.join(school, "data", "gpt145-gpt2.jsonl")),
                        ("gpt2-medium", os.path.join(school, "data", "gpt145-gpt2-medium.jsonl")),
                        ("gpt2 after the school", os.path.join(args.data, "gpt149-gpt2.jsonl"))):
        if os.path.exists(path):
            with open(path) as fh:
                gpt.append((label, {(r["uuid"], "squad"): r for r in map(json.loads, fh)}))

    print("real questions, the %s half: %d answers of %d pages; %.1f %% of one word, %.1f %% of two or three" % (
        args.part, len(probes), sum(p["nth"] == 0 for p in probes),
        100 * np.mean([p["words"] == 1 for p in probes]), 100 * np.mean([2 <= p["words"] <= 3 for p in probes])))
    for label, sums in readers:
        print(show(label, line_of(sums, every)))
    for label, rows in gpt:
        print(gpt_line(label, rows, every))
    for what, pick in LENGTHS:
        ks = [(p["uuid"], p["cond"]) for p in probes if pick(p["words"])]
        print("  answers of %s (%d)" % (what, len(ks)))
        for label, sums in readers:
            print(show(label, line_of(sums, ks)))
        for label, rows in gpt:
            print(gpt_line(label, rows, ks))
    for what, pick in (("the first question of a page", lambda n: n == 0), ("the later questions of a page", lambda n: n > 0)):
        ks = [(p["uuid"], p["cond"]) for p in probes if pick(p["nth"])]
        print("  %s (%d)" % (what, len(ks)))
        for label, sums in readers:
            print(show(label, line_of(sums, ks)))
        for label, rows in gpt:
            print(gpt_line(label, rows, ks))
    if args.part != "test":
        return

    rows = dict(gpt)
    tuned, small = rows.get("gpt2 after the school"), rows.get("gpt2")
    if tuned is None or small is None or not mine:
        print("rules: a reader is missing")
        sys.exit(1)
    print("rules")
    t, s = gpt_numbers(tuned, every), gpt_numbers(small, every)
    print("  A: GPT-2 small after the school: the answer costs %.2f bits (before the school %.2f), every token more than "
          "a half %.1f %% (%.1f %%), the whole answer more than a half %.1f %% (%.1f %%), every token the likeliest "
          "%.1f %% (%.1f %%)" % (t[1], s[1], t[0], s[0], t[2], s[2], t[3], s[3]))
    mine.sort(key=lambda m: m[:3])
    label, sums = mine[0][2], mine[0][3]
    got = line_of(sums, every)
    fewer, more = got[1] < t[1], got[0] > t[0]
    verdict = "the pointer reads better than the reference" if fewer and more else \
        "the pointer reads worse than the reference" if not fewer and not more else "mixed"
    print("  B: the pointer the dev half chose is %s: written %.1f %% against every token more than a half %.1f %%; the "
          "answer costs %.2f bits against %.2f; the whole answer more than a half %.1f %% against %.1f %% (the reference "
          "is GPT-2 small after the same school): %s" % (label, got[0], t[0], got[1], t[1], got[4], t[2], verdict))
    print("  C: of the way from GPT-2 small before the school (%.2f bits) to after it (%.2f), the pointer (%.2f) stands "
          "at %.0f %%" % (s[1], t[1], got[1], 100 * (s[1] - got[1]) / (s[1] - t[1]) if s[1] != t[1] else float("nan")))


if __name__ == "__main__":
    main()
