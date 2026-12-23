"""Stage 146: the answers by the rules of README.  The pointers that search the page (seek-squad, seek-both) next to
their twins of stage 145 that do not (squad, both), the pointer of stage 144, the cell alone and GPT-2.

    python decide146.py            # the test half of the real questions, the test of stage 139, the test of enwik8
    python decide146.py --part dev # the same table for the half an epoch was chosen by (no rules)
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage145"))
sys.path.insert(0, os.path.join(HERE, "..", "stage144"))
sys.path.insert(0, os.path.join(HERE, "..", "stage139"))
import decide144  # noqa: E402
import decide145  # noqa: E402
import point144  # noqa: E402
import point146  # noqa: E402
import score139  # noqa: E402
import states144  # noqa: E402
from decide145 import LENGTHS, LN2, gpt_line, line_of, show  # noqa: E402

MINE = ("seek-squad", "seek-both")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="test", choices=("test", "dev"))
    ap.add_argument("--data", default=os.path.join(HERE, "data"))
    ap.add_argument("--school", default=os.path.join(HERE, "..", "stage145"), help="the folder of stage 145")
    ap.add_argument("--before", default=os.path.join(HERE, "..", "stage144"), help="the folder of stage 144")
    ap.add_argument("--chosen", help="the pointer of stage 144 (default: the last word of its logs/choice.txt)")
    ap.add_argument("--rules", action="store_true", help="print the lines of the rules for the dev half too (a trial)")
    args = ap.parse_args()
    chosen = args.chosen or decide145.chosen_of(os.path.join(args.before, "logs", "choice.txt"))
    old = "stage 144 %s (templates)" % chosen
    counts = point146.counts_of(os.path.join(args.data, "word-counts.npz"))
    table = {}

    # the real questions
    with open(os.path.join(args.school, "data", "school-probes.jsonl")) as fh:
        probes = [p for p in map(json.loads, fh) if p["split"] == "valid" and p["part"] == args.part]
    for p in probes:
        p["words"] = len(p["obj"].split())
    points = states144.load(os.path.join(args.school, "data", "states", "squad-valid"))
    words = point146.Words(points, counts)
    readers = [("the cell alone", decide144.sums_of(points.ll, probes), None)]
    for label, name, head in ((old, "t-rex", os.path.join(args.before, "data", "heads", chosen + ".pt")),
                              ("stage 145 squad", "squad", os.path.join(args.school, "data", "heads", "squad.pt")),
                              ("stage 145 both", "both", os.path.join(args.school, "data", "heads", "both.pt"))):
        path = os.path.join(args.school, "data", "ll", "%s.squad-valid.npy" % name)
        if os.path.exists(path):
            readers.append((label, decide144.sums_of(np.load(path), probes),
                            decide144.look(point144.head_of(head)[0], points, probes)))
    for name in MINE:
        path = os.path.join(args.data, "ll", "%s.squad-valid.npy" % name)
        if os.path.exists(path):
            head = point146.head_of(os.path.join(args.data, "heads", name + ".pt"))[0]
            readers.append((name, decide144.sums_of(np.load(path), probes), point146.look(head, points, words, probes)))
    gpt = []
    for name in ("gpt2", "gpt2-medium"):
        path = os.path.join(args.school, "data", "gpt145-%s.jsonl" % name)
        if os.path.exists(path):
            with open(path) as fh:
                gpt.append((name, {(r["uuid"], "squad"): r for r in map(json.loads, fh)}))
    every = [(p["uuid"], p["cond"]) for p in probes]
    wordy = [(p["uuid"], p["cond"]) for p in probes if point146.IS_WORD[p["obj"].encode()[0]]]
    print("real questions, the %s half: %d answers of %d pages; %.1f %% of one word, %.1f %% of two or three" % (
        args.part, len(probes), sum(p["nth"] == 0 for p in probes),
        100 * np.mean([p["words"] == 1 for p in probes]), 100 * np.mean([2 <= p["words"] <= 3 for p in probes])))
    for label, sums, seen in readers:
        got = line_of(sums, every)
        table[(label, "squad")] = got
        line = show(label, got)
        if seen is not None:
            v = np.array([seen[k] for k in wordy], dtype=np.float64)
            line += "; where the answer begins with a word (%d): 'none of them' gets %.2f, the first word of the " \
                    "answer %.2f, the first choice is that word at %5.1f %%" % (
                        len(wordy), v[:, 0].mean(), v[:, 1].mean(), 100 * v[:, 2].mean())
            table[(label, "first")] = 100 * v[:, 2].mean()
        print(line)
    for name, rows in gpt:
        print(gpt_line(name, rows, every))
        table[(name, "squad")] = -np.mean([rows[k]["sum"] for k in every]) / LN2
    for what, pick in LENGTHS:
        ks = [(p["uuid"], p["cond"]) for p in probes if pick(p["words"])]
        print("  answers of %s (%d)" % (what, len(ks)))
        for label, sums, _ in readers:
            print(show(label, line_of(sums, ks)))
        for name, rows in gpt:
            print(gpt_line(name, rows, ks))
    for what, pick in (("the first question of a page", lambda n: n == 0), ("the later questions of a page", lambda n: n > 0)):
        ks = [(p["uuid"], p["cond"]) for p in probes if pick(p["nth"])]
        print("  %s (%d)" % (what, len(ks)))
        for label, sums, _ in readers:
            print(show(label, line_of(sums, ks)))
        for name, rows in gpt:
            print(gpt_line(name, rows, ks))

    # the template questions of stage 139, plain answers
    for split in ("test", "valid"):
        facts = [p for p in score139.probes_of(split) if p["form"] == "plain" and p["cond"] in ("sentence", "page")]
        new = decide144.new_relations({p["relation"] for p in facts})
        cell = states144.load(os.path.join(args.before, "data", "states", "facts-%s" % split)).ll
        fr = [("the cell alone", decide144.sums_of(cell, facts))]
        for label, path in ((old, os.path.join(args.before, "data", "ll", "%s.facts-%s.npy" % (chosen, split))),
                            ("stage 145 squad", os.path.join(args.school, "data", "ll", "squad.facts-%s.npy" % split)),
                            ("stage 145 both", os.path.join(args.school, "data", "ll", "both.facts-%s.npy" % split))) + tuple(
                                (name, os.path.join(args.data, "ll", "%s.facts-%s.npy" % (name, split))) for name in MINE):
            if os.path.exists(path):
                fr.append((label, decide144.sums_of(np.load(path), facts)))
        print("template questions of stage 139, %s" % split)
        for what, tag, pick in (
                ("with the sentence, all", "sentence", lambda p: p["cond"] == "sentence"),
                ("with the sentence, the relations the school of stage 142 asks", "known", lambda p: p["cond"] == "sentence" and p["relation"] not in new),
                ("with the sentence, the relations it does not ask", "new", lambda p: p["cond"] == "sentence" and p["relation"] in new),
                ("with the page that holds the answer, all", "page+", lambda p: p["cond"] == "page" and p["in_passage"]),
                ("with the page that holds the answer, the relations the school asks", "page+known", lambda p: p["cond"] == "page" and p["in_passage"] and p["relation"] not in new),
                ("with the page that holds the answer, the relations it does not ask", "page+new", lambda p: p["cond"] == "page" and p["in_passage"] and p["relation"] in new)):
            ks = [(p["uuid"], p["cond"]) for p in facts if pick(p)]
            print("  %s (%d facts)" % (what, len(ks)))
            for label, sums in fr:
                got = line_of(sums, ks)
                table[(label, split, tag)] = got
                print(show(label, got))

    plain = {}
    for label, path in ((old, os.path.join(args.before, "data", "ll", "%s.enwik8-test.npy" % chosen)),
                        ("stage 145 squad", os.path.join(args.school, "data", "ll", "squad.enwik8-test.npy")),
                        ("stage 145 both", os.path.join(args.school, "data", "ll", "both.enwik8-test.npy"))) + tuple(
                            (name, os.path.join(args.data, "ll", "%s.enwik8-test.npy" % name)) for name in MINE):
        if os.path.exists(path):
            plain[label] = -np.load(path).astype(np.float64).mean() / LN2
    if plain:
        cell = -states144.load(os.path.join(args.before, "data", "states", "enwik8-test")).ll.mean() / LN2
        print("the test of enwik8: the cell alone %.4f; %s" % (cell, "; ".join("%s %.4f" % kv for kv in plain.items())))
    if args.part != "test" and not args.rules:
        return

    print("The rules of README (the %s half of the real questions, the test of stage 139, the test of enwik8)" % args.part)
    word = lambda v: "reads" if v >= 50 else "in part" if v >= 20 else "does not read"
    step = lambda d: "helps" if d >= 3 else "hinders" if d <= -3 else "does not change"
    a, twin = table[("seek-both", "squad")], table[("stage 145 both", "squad")]
    print("  A: real questions, the pointer seek-both: written %.1f %% of %d: %s" % (a[0], len(every), word(a[0])))
    d = twin[1] - a[1]
    print("  B: the answer to a real question costs %.2f bits, with its twin of stage 145 that does not search %.2f "
          "(%.2f bits less; written %.1f %% against %.1f %%; the first choice is the first word of the answer at "
          "%.1f %% against %.1f %%): %s" % (
              a[1], twin[1], d, a[0], twin[0], table[("seek-both", "first")], table[("stage 145 both", "first")],
              "the search of the page helps to read" if d >= 1 else "helps a little" if d >= 0.3 else "does not help"))
    for rule, tag, what in (("C", "page+", "template questions with the page that holds the answer"),
                            ("D", "sentence", "template questions with the sentence")):
        m, t = table[("seek-both", "test", tag)], table[("stage 145 both", "test", tag)]
        print("  %s: %s: written %.1f %%, the twin %.1f %% (%+.1f); the answer costs %.2f bits, the twin %.2f: %s" % (
            rule, what, m[0], t[0], m[0] - t[0], m[1], t[1], step(m[0] - t[0])))
    if "seek-both" in plain:
        change = 100 * (plain["seek-both"] / 1.0810 - 1)
        print("  E: the test of enwik8 with the pointer seek-both %.4f, with the pointer of stage 141 1.0810 (%+.2f %%): %s" % (
            plain["seek-both"], change, "costs" if change >= 0.1 else "helps" if change <= -0.1 else "does not cost"))
    if ("gpt2-medium", "squad") in table:
        g = table[("gpt2-medium", "squad")]
        d = g - a[1]
        print("  F: GPT-2 medium on the same pages: the answer costs %.2f bits, with the pointer seek-both %.2f "
              "(%.2f bits less): %s" % (
                  g, a[1], d, "reads better than GPT-2 medium" if d >= 0.5 else "worse than GPT-2 medium" if d <= -0.5
                  else "level with GPT-2 medium"))
    if ("seek-squad", "squad") in table:
        s = table[("seek-squad", "squad")]
        print("  G: the pointer seek-squad (the school of real questions only): real questions written %.1f %%, the "
              "answer costs %.2f bits; template questions with the sentence written %.1f %%" % (
                  s[0], s[1], table[("seek-squad", "test", "sentence")][0]))


if __name__ == "__main__":
    main()
