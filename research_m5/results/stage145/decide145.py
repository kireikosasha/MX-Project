"""Stage 145: the answers by the rules of README.

    python decide145.py            # the test half of the real questions, the test of stage 139, the test of enwik8
    python decide145.py --part dev # the same table for the half an epoch was chosen by (no rules)
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage144"))
sys.path.insert(0, os.path.join(HERE, "..", "stage139"))
import decide144  # noqa: E402
import point144  # noqa: E402
import score139  # noqa: E402
import states144  # noqa: E402

LN2 = math.log(2)
HALF = math.log(0.5)
TENTH = math.log(0.1)
LENGTHS = (("one word", lambda n: n == 1), ("two or three words", lambda n: 2 <= n <= 3), ("four words and more", lambda n: n >= 4))


def chosen_of(path):
    with open(path) as fh:
        name = fh.read().split()[-1]
    assert name in decide144.NAMES, name
    return name


def line_of(sums, ks):
    whole = np.array([sums[k].sum() for k in ks])
    return (100 * float(np.mean([bool((sums[k] > HALF).all()) for k in ks])), -float(whole.mean()) / LN2,
            math.exp(float(np.median(whole))), 100 * float((whole > TENTH).mean()), 100 * float((whole > HALF).mean()))


def show(label, got):
    return "    %-34s written %5.1f %%; the answer costs %5.2f bits, the middle answer gets %.3f, more than 0.1 gets " \
           "%5.1f %%, more than a half %5.1f %%" % ((label,) + got)


def gpt_line(label, rows, ks):
    whole = np.array([rows[k]["sum"] for k in ks])
    return "    %-34s every token more than a half %5.1f %%; the answer costs %5.2f bits, the middle answer gets %.3f, " \
           "more than 0.1 gets %5.1f %%, more than a half %5.1f %%; every token the likeliest %5.1f %%" % (
               label, 100 * np.mean([rows[k]["least"] > HALF for k in ks]), -whole.mean() / LN2,
               math.exp(np.median(whole)), 100 * (whole > TENTH).mean(), 100 * (whole > HALF).mean(),
               100 * np.mean([rows[k]["greedy"] for k in ks]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="test", choices=("test", "dev"))
    ap.add_argument("--data", default=os.path.join(HERE, "data"))
    ap.add_argument("--before", default=os.path.join(HERE, "..", "stage144"), help="the folder of stage 144")
    ap.add_argument("--chosen", help="the pointer of stage 144 (default: the last word of its logs/choice.txt)")
    ap.add_argument("--rules", action="store_true", help="print the lines of the rules for the dev half too (a trial)")
    args = ap.parse_args()
    chosen = args.chosen or chosen_of(os.path.join(args.before, "logs", "choice.txt"))
    old = "stage 144 %s (templates)" % chosen
    table = {}

    # the real questions
    with open(os.path.join(args.data, "school-probes.jsonl")) as fh:
        probes = [p for p in map(json.loads, fh) if p["split"] == "valid" and p["part"] == args.part]
    for p in probes:
        p["words"] = len(p["obj"].split())
    points = states144.load(os.path.join(args.data, "states", "squad-valid"))
    readers = [("the cell alone", decide144.sums_of(points.ll, probes), None)]
    for label, name, head in ((old, "t-rex", os.path.join(args.before, "data", "heads", chosen + ".pt")),
                              ("squad", "squad", os.path.join(args.data, "heads", "squad.pt")),
                              ("both", "both", os.path.join(args.data, "heads", "both.pt"))):
        path = os.path.join(args.data, "ll", "%s.squad-valid.npy" % name)
        if os.path.exists(path):
            readers.append((label, decide144.sums_of(np.load(path), probes),
                            decide144.look(point144.head_of(head)[0], points, probes)))
    gpt = []
    for name in ("gpt2", "gpt2-medium"):
        path = os.path.join(args.data, "gpt145-%s.jsonl" % name)
        if os.path.exists(path):
            with open(path) as fh:
                gpt.append((name, {(r["uuid"], "squad"): r for r in map(json.loads, fh)}))
    every = [(p["uuid"], p["cond"]) for p in probes]
    wordy = [(p["uuid"], p["cond"]) for p in probes if point144.point141.IS_WORD[p["obj"].encode()[0]]]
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
                            ("squad", os.path.join(args.data, "ll", "squad.facts-%s.npy" % split)),
                            ("both", os.path.join(args.data, "ll", "both.facts-%s.npy" % split))):
            if os.path.exists(path):
                fr.append((label, decide144.sums_of(np.load(path), facts)))
        print("template questions of stage 139, %s" % split)
        for what, tag, pick in (
                ("with the sentence, all", "sentence", lambda p: p["cond"] == "sentence"),
                ("with the sentence, the relations the school of stage 142 asks", "known", lambda p: p["cond"] == "sentence" and p["relation"] not in new),
                ("with the sentence, the relations it does not ask", "new", lambda p: p["cond"] == "sentence" and p["relation"] in new),
                ("with the page that holds the answer, all", "page+", lambda p: p["cond"] == "page" and p["in_passage"])):
            ks = [(p["uuid"], p["cond"]) for p in facts if pick(p)]
            print("  %s (%d facts)" % (what, len(ks)))
            for label, sums in fr:
                got = line_of(sums, ks)
                table[(label, split, tag)] = got
                print(show(label, got))

    plain = {}
    for label, path in ((old, os.path.join(args.before, "data", "ll", "%s.enwik8-test.npy" % chosen)),
                        ("squad", os.path.join(args.data, "ll", "squad.enwik8-test.npy")),
                        ("both", os.path.join(args.data, "ll", "both.enwik8-test.npy"))):
        if os.path.exists(path):
            plain[label] = -np.load(path).astype(np.float64).mean() / LN2
    if plain:
        cell = -states144.load(os.path.join(args.before, "data", "states", "enwik8-test")).ll.mean() / LN2
        print("the test of enwik8: the cell alone %.4f; %s" % (cell, "; ".join("%s %.4f" % kv for kv in plain.items())))
    if args.part != "test" and not args.rules:
        return

    print("The rules of README (the %s half of the real questions, the test of stage 139, the test of enwik8)" % args.part)
    word = lambda v: "reads" if v >= 50 else "in part" if v >= 20 else "does not read"
    a = table[("squad", "squad")]
    print("  A: real questions, the pointer squad: written %.1f %% of %d: %s" % (a[0], len(every), word(a[0])))
    if ("gpt2-medium", "squad") in table:
        g = table[("gpt2-medium", "squad")]
        d = g - a[1]
        print("  B: the answer costs %.2f bits, GPT-2 medium on the same pages %.2f (%+.2f): %s" % (
            a[1], g, -d, "reads better than GPT-2 medium" if d >= 0.5 else "worse than GPT-2 medium" if d <= -0.5 else
            "level with GPT-2 medium"))
    c = table[("squad", "test", "sentence")]
    print("  C: the pointer squad on the template questions with the sentence: written %.1f %% of 1050 facts: %s" % (
        c[0], "carries over" if c[0] >= 20 else "in part" if c[0] >= 5 else "does not carry over"))
    if ("both", "squad") in table:
        b, t, bt = table[("both", "squad")], table[(old, "test", "sentence")], table[("both", "test", "sentence")]
        d1, d2 = b[0] - a[0], bt[0] - t[0]
        print("  D: the pointer both: real questions %.1f %% (squad %.1f %%, %+.1f), template questions %.1f %% (the "
              "pointer of stage 144 %.1f %%, %+.1f): %s" % (
                  b[0], a[0], d1, bt[0], t[0], d2,
                  "one school does for both kinds" if min(d1, d2) >= -3 else "the kinds of questions hinder each other"))
    if "both" in plain:
        change = 100 * (plain["both"] / 1.0810 - 1)
        print("  E: the test of enwik8 with the pointer both %.4f, with the pointer of stage 141 1.0810 (%+.2f %%): %s" % (
            plain["both"], change, "costs" if change >= 0.1 else "helps" if change <= -0.1 else "does not cost"))
    if (old, "squad") in table:
        t = table[(old, "squad")]
        print("  F: the pointer of stage 144 (templates only) on the real questions: written %.1f %%, the answer costs "
              "%.2f bits" % (t[0], t[1]))


if __name__ == "__main__":
    main()
