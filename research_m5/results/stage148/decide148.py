"""Stage 148: the answers by the rules of README.  The pointers that read the found place again (again-squad,
again-both) next to their first readings alone (seek-squad, seek-both of stage 146), the twins of stage 145 that do
not search, the cell alone and GPT-2.

    python decide148.py            # the test half of the real questions, the test of stage 139, the test of enwik8
    python decide148.py --part dev # the same table for the half an epoch was chosen by (no rules)
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for stage in ("stage146", "stage145", "stage144", "stage139"):
    sys.path.insert(0, os.path.join(HERE, "..", stage))
import decide144  # noqa: E402
import point146  # noqa: E402
import point148  # noqa: E402
import score139  # noqa: E402
import states144  # noqa: E402
from decide145 import LENGTHS, LN2, gpt_line, line_of, show  # noqa: E402

PAIRS = (("again-squad", "seek-squad"), ("again-both", "seek-both"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="test", choices=("test", "dev"))
    ap.add_argument("--data", default=os.path.join(HERE, "data"))
    ap.add_argument("--seek", default=os.path.join(HERE, "..", "stage146"), help="the folder of stage 146")
    ap.add_argument("--school", default=os.path.join(HERE, "..", "stage145"), help="the folder of stage 145")
    ap.add_argument("--before", default=os.path.join(HERE, "..", "stage144"), help="the folder of stage 144")
    ap.add_argument("--rules", action="store_true", help="print the lines of the rules for the dev half too (a trial)")
    args = ap.parse_args()
    counts = point146.counts_of(os.path.join(args.seek, "data", "word-counts.npz"))
    table = {}

    # the real questions
    with open(os.path.join(args.school, "data", "school-probes.jsonl")) as fh:
        probes = [p for p in map(json.loads, fh) if p["split"] == "valid" and p["part"] == args.part]
    for p in probes:
        p["words"] = len(p["obj"].split())
    points = states144.load(os.path.join(args.school, "data", "states", "squad-valid"))
    words = point146.Words(points, counts)
    readers = [("the cell alone", decide144.sums_of(points.ll, probes), None)]
    for label, name in (("stage 145 squad", "squad"), ("stage 145 both", "both")):
        path = os.path.join(args.school, "data", "ll", "%s.squad-valid.npy" % name)
        if os.path.exists(path):
            readers.append((label, decide144.sums_of(np.load(path), probes), None))
    for again, first in PAIRS:
        one = os.path.join(args.seek, "data", "ll", "%s.squad-valid.npy" % first)
        two = os.path.join(args.data, "ll", "%s.squad-valid.npy" % again)
        if not (os.path.exists(one) and os.path.exists(two)):
            continue
        head = point146.head_of(os.path.join(args.seek, "data", "heads", first + ".pt"))[0]
        reader, k = point148.again_of(os.path.join(args.data, "heads", again + ".pt"))
        seen = point148.look(head, reader, points, words, probes, k["tau"])
        readers.append((first, decide144.sums_of(np.load(one), probes), seen[0]))
        readers.append((again, decide144.sums_of(np.load(two), probes), seen[1]))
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
    def files(text):
        out = [("stage 145 squad", os.path.join(args.school, "data", "ll", "squad.%s.npy" % text)),
               ("stage 145 both", os.path.join(args.school, "data", "ll", "both.%s.npy" % text))]
        for again, first in PAIRS:
            out.append((first, os.path.join(args.seek, "data", "ll", "%s.%s.npy" % (first, text))))
            out.append((again, os.path.join(args.data, "ll", "%s.%s.npy" % (again, text))))
        return [(label, path) for label, path in out if os.path.exists(path)]

    for split in ("test", "valid"):
        facts = [p for p in score139.probes_of(split) if p["form"] == "plain" and p["cond"] in ("sentence", "page")]
        new = decide144.new_relations({p["relation"] for p in facts})
        cell = states144.load(os.path.join(args.before, "data", "states", "facts-%s" % split)).ll
        fr = [("the cell alone", decide144.sums_of(cell, facts))]
        fr += [(label, decide144.sums_of(np.load(path), facts)) for label, path in files("facts-%s" % split)]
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

    plain = {label: -np.load(path).astype(np.float64).mean() / LN2 for label, path in files("enwik8-test")}
    if plain:
        cell = -states144.load(os.path.join(args.before, "data", "states", "enwik8-test")).ll.mean() / LN2
        print("the test of enwik8: the cell alone %.4f; %s" % (cell, "; ".join("%s %.4f" % kv for kv in plain.items())))
    if args.part != "test" and not args.rules:
        return

    for name in ("again-both", "seek-both"):
        if (name, "squad") not in table or (name, "test", "sentence") not in table or name not in plain:
            print("rules: the readings of %s are missing" % name)
            sys.exit(1)
    print("The rules of README (the %s half of the real questions, the test of stage 139, the test of enwik8)" % args.part)
    word = lambda v: "reads" if v >= 50 else "in part" if v >= 20 else "does not read"
    step = lambda d: "helps" if d >= 3 else "hinders" if d <= -3 else "does not change"
    a, twin = table[("again-both", "squad")], table[("seek-both", "squad")]
    print("  A: real questions, the pointer again-both: written %.1f %% of %d: %s" % (a[0], len(every), word(a[0])))
    more, less = a[0] - twin[0], twin[1] - a[1]
    verdict = "the second reading helps to read" if more >= 3 and less >= 0.3 else \
        "does not help" if abs(more) < 1 and abs(less) < 0.1 else \
        "helps a little" if more >= 0 and less >= 0 else "hinders" if more <= 0 and less <= 0 else "mixed"
    print("  B: against its first reading alone (seek-both): written %.1f %% against %.1f %% (%+.1f); the answer costs "
          "%.2f bits against %.2f (%.2f bits less); the first choice is the first word of the answer at %.1f %% "
          "against %.1f %%: %s" % (a[0], twin[0], more, a[1], twin[1], less, table[("again-both", "first")],
                                   table[("seek-both", "first")], verdict))
    for rule, tag, what in (("C", "sentence", "template questions with the sentence"),
                            ("D", "page+", "template questions with the page that holds the answer")):
        m, t = table[("again-both", "test", tag)], table[("seek-both", "test", tag)]
        print("  %s: %s: written %.1f %%, the first reading alone %.1f %% (%+.1f); the answer costs %.2f bits, the first "
              "reading alone %.2f: %s" % (rule, what, m[0], t[0], m[0] - t[0], m[1], t[1], step(m[0] - t[0])))
    change = 100 * (plain["again-both"] / plain["seek-both"] - 1)
    print("  E: the test of enwik8 with again-both %.4f, with its first reading alone %.4f (%+.2f %%): %s" % (
        plain["again-both"], plain["seek-both"], change,
        "costs" if change >= 0.1 else "helps" if change <= -0.1 else "does not cost"))
    if ("gpt2-medium", "squad") in table:
        g = table[("gpt2-medium", "squad")]
        d = g - a[1]
        print("  F: GPT-2 medium on the same pages, not taught: the answer costs %.2f bits, with the pointer again-both "
              "%.2f (%.2f bits less): %s" % (
                  g, a[1], d, "reads better than GPT-2 medium" if d >= 0.5 else "worse than GPT-2 medium" if d <= -0.5
                  else "level with GPT-2 medium"))
    if ("again-squad", "squad") in table and ("seek-squad", "squad") in table:
        s, t = table[("again-squad", "squad")], table[("seek-squad", "squad")]
        print("  G: the pointer again-squad (the school of real questions only): real questions written %.1f %% (its "
              "first reading alone %.1f %%), the answer costs %.2f bits (%.2f); the first choice is right at %.1f %% "
              "(%.1f %%)" % (s[0], t[0], s[1], t[1], table[("again-squad", "first")], table[("seek-squad", "first")]))


if __name__ == "__main__":
    main()
