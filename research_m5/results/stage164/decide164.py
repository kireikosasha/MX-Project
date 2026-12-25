"""Stage 164: the answer by the rule of README.  Second readers on the first reading whole-6, each taught on one
text with the library of 900 MB: asis (the school text 1 as it is) and shuf (the same pages, the questions of every
page in a random order: the place of a question says nothing).  They read every real question alone on its page
(alone8 of stage 162) -- the rule -- and the pages of find8 of stage 156 (the way "given"), where the questions
stand as in the school.  Beside them: the first reading alone, five (the ready device) and, on find8, three.

    python decide164.py --part dev
    python decide164.py            # the test half and the rule
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage158"))
import decide158 as D  # noqa: E402  (it puts the stages it needs on the path)
import decide144  # noqa: E402
import point146  # noqa: E402
import states144  # noqa: E402

R = os.path.join(HERE, "..")
SIZES = (("answers of one word", lambda p: len(p["obj"].split()) == 1),
         ("answers of two or three words", lambda p: 2 <= len(p["obj"].split()) <= 3),
         ("longer answers", lambda p: len(p["obj"].split()) > 3))


def first_alone(ll, probes):
    """Written and the bits of an answer for the first reading without a second one."""
    sums = decide144.sums_of(ll, probes)
    rows = [sums[(p["uuid"], p["cond"])] for p in probes]
    return (100.0 * float(np.mean([bool((r > D.HALF).all()) for r in rows])),
            -float(np.mean([float(r.sum()) for r in rows])) / D.LN2)


def places(probes, written):
    """Written by the place the question has on its page in the school."""
    return ", ".join("%d: %.1f %%" % (nth + 1, written([p for p in probes if p["nth"] == nth])) for nth in range(5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="test", choices=("test", "dev"))
    ap.add_argument("--data", default=os.path.join(HERE, "data"))
    ap.add_argument("--first", default=os.path.join(D.POINTERS, "whole-6.pt"))
    ap.add_argument("--counts", default=os.path.join(R, "stage146", "data", "word-counts.npz"))
    ap.add_argument("--find", default=os.path.join(R, "stage156", "data"))
    ap.add_argument("--alone", default=os.path.join(R, "stage162", "data"), help="alone8, its states and probes")
    args = ap.parse_args()
    mine = os.path.join(args.data, "ll")
    here = lambda name: os.path.join(args.data, "heads", name + ".pt")
    five, three = os.path.join(D.POINTERS, "five.pt"), os.path.join(R, "stage155", "data", "heads", "three.pt")
    with open(os.path.join(args.alone, "alone-probes.jsonl")) as fh:
        lone = [p for p in map(json.loads, fh) if p["part"] == args.part]
    with open(os.path.join(args.find, "find-probes.jsonl")) as fh:
        given = [p for p in map(json.loads, fh) if p["cond"] == "given" and p["part"] == args.part]
    counts = point146.counts_of(args.counts)
    head = point146.head_of(args.first)[0]
    lines = {}
    for label, key, folder, probes, whole, readers in (
            ("every question alone on its page (alone8 of stage 162)", "alone",
             os.path.join(args.alone, "states", "alone"), lone, os.path.join(mine, "whole-6.alone.npy"),
             (("five", five, os.path.join(args.alone, "ll", "five.alone.npy")),
              ("asis", here("asis"), os.path.join(mine, "asis.alone.npy")),
              ("shuf", here("shuf"), os.path.join(mine, "shuf.alone.npy")))),
            ("the questions as in the school (find8 of stage 156, the page given)", "find",
             os.path.join(args.find, "states", "find"), given, os.path.join(args.find, "ll", "whole-6.find.npy"),
             (("three", three, os.path.join(R, "stage158", "data", "ll", "three.find.npy")),
              ("five", five, os.path.join(args.find, "ll", "five.find.npy")),
              ("asis", here("asis"), os.path.join(mine, "asis.find.npy")),
              ("shuf", here("shuf"), os.path.join(mine, "shuf.find.npy"))))):
        points = states144.load(folder)
        words = point146.Words(points, counts)
        print("%s, the library of 900 MB: %d answers of the %s half" % (label, len(probes), args.part))
        ll = np.load(whole)
        lines[("first", key)] = first_alone(ll, probes)
        print("    %-34s written %5.1f %%; the answer costs %5.2f bits" % (
            ("the first reading alone",) + lines[("first", key)]))
        print("        by the place of the question on its page in the school: %s" % places(
            probes, lambda some: first_alone(ll, some)[0]))
        for name, path, file in readers:
            got = D.read(path, head, [(points, words, probes, np.load(file))])
            lines[(name, key)] = D.numbers(got, probes)
            print(D.show(name, lines[(name, key)]))
            print("        by the place of the question on its page in the school: %s" % places(
                probes, lambda some: D.numbers(got, some)[0]))
            for said, pick in SIZES:
                some = [p for p in probes if pick(p)]
                print("        %-30s (%4d): written %5.1f %%" % (said, len(some), D.numbers(got, some)[0]))
        del points, words
    if args.part != "test":
        return
    a, s = lines[("asis", "alone")], lines[("shuf", "alone")]
    diff = s[0] - a[0]
    word = ("a school without the hint of the place lifts the reading of a question that stands alone"
            if diff >= 1.5 else
            "a school without the hint of the place does not lift the reading of a question that stands alone"
            if diff < 0.5 else
            "a school without the hint of the place lifts the reading of a question that stands alone a little")
    print("The rule of README (the test half of the real questions, every question alone on its page)")
    print("  S: shuf (the questions of a page of its school in a random order) writes %.1f %% of the answers, asis "
          "(the same school as it is) %.1f %% (%+.1f); the answer costs %.2f bits against %.2f; the first choice is "
          "right at %.1f %% against %.1f %% (%+.1f): %s" % (
              s[0], a[0], diff, s[1], a[1], s[2], a[2], s[2] - a[2], word))
    b, t = lines[("asis", "find")], lines[("shuf", "find")]
    print("     where the questions stand as in the school: shuf %.1f %%, asis %.1f %% (%+.1f); %.2f bits against "
          "%.2f; the first choice %.1f %% against %.1f %%" % (t[0], b[0], t[0] - b[0], t[1], b[1], t[2], b[2]))


if __name__ == "__main__":
    main()
