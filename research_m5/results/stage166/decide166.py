"""Stage 166: the answer by the rules of README.  The whole device taught on one text with the library of 900 MB,
twice: on the school text 1 as it is (the first reading first-asis and the second reader asis2 on top of it) and on
the same pages with the questions of every page in a random order (first-shuf and shuf2).  Both read every real
question alone on its page (alone8 of stage 162) -- the rules -- and the pages of find8 of stage 156 (the way
"given"), where the questions stand as in the school.  Beside them: the first readings without a second one, the
readers of stage 164 (asis and shuf on whole-6, which had learnt the hint) and five (the ready device).

    python decide166.py --part dev
    python decide166.py            # the test half and the rules
"""
import argparse
import json
import math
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


def first_alone(ll, probes):
    """Written and the bits of an answer for a first reading without a second one."""
    sums = decide144.sums_of(ll, probes)
    rows = [sums[(p["uuid"], p["cond"])] for p in probes]
    return (100.0 * float(np.mean([bool((r > D.HALF).all()) for r in rows])),
            -float(np.mean([float(r.sum()) for r in rows])) / D.LN2)


def places(probes, written):
    """Written by the place the question has on its page in the school."""
    return ", ".join("%d: %.1f %%" % (nth + 1, written([p for p in probes if p["nth"] == nth])) for nth in range(5))


def sign(a, b):
    """Two-sided sign test: the chance of a split at least this uneven among a + b answers only one has written."""
    n, k = a + b, min(a, b)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n)


def pair(one, two, probes):
    """The same answers read by two devices: the difference of written (two - one) and the words about it."""
    keys = [(p["uuid"], p["cond"]) for p in probes]
    only_1 = sum(one[k][1] and not two[k][1] for k in keys)
    only_2 = sum(two[k][1] and not one[k][1] for k in keys)
    both = sum(one[k][1] and two[k][1] for k in keys)
    diff = 100.0 * (only_2 - only_1) / max(1, len(keys))
    return diff, "of %d answers both wrote %d, only the first %d, only the second %d (%+.1f points; a split this " \
                 "uneven by chance: %.4f)" % (len(keys), both, only_1, only_2, diff, sign(only_1, only_2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="test", choices=("test", "dev"))
    ap.add_argument("--data", default=os.path.join(HERE, "data"))
    ap.add_argument("--counts", default=os.path.join(R, "stage146", "data", "word-counts.npz"))
    ap.add_argument("--find", default=os.path.join(R, "stage156", "data"))
    ap.add_argument("--alone", default=os.path.join(R, "stage162", "data"), help="alone8, its states and probes")
    ap.add_argument("--before", default=os.path.join(R, "stage164", "data"), help="asis and shuf on whole-6")
    args = ap.parse_args()
    mine = lambda name: os.path.join(args.data, "ll", name)
    here = lambda name: os.path.join(args.data, "heads", name + ".pt")
    old = lambda name: os.path.join(args.before, "ll", name)
    whole = os.path.join(D.POINTERS, "whole-6.pt")
    five = os.path.join(D.POINTERS, "five.pt")
    with open(os.path.join(args.alone, "alone-probes.jsonl")) as fh:
        lone = [p for p in map(json.loads, fh) if p["part"] == args.part]
    with open(os.path.join(args.find, "find-probes.jsonl")) as fh:
        given = [p for p in map(json.loads, fh) if p["cond"] == "given" and p["part"] == args.part]
    counts = point146.counts_of(args.counts)
    heads = {}

    def head_of(path):
        if path not in heads:
            heads[path] = point146.head_of(path)[0]
        return heads[path]

    got = {}
    for label, key, folder, probes, firsts, readers in (
            ("every question alone on its page (alone8 of stage 162)", "alone",
             os.path.join(args.alone, "states", "alone"), lone,
             (("the first reading whole-6 (five texts as they are)", old("whole-6.alone.npy")),
              ("the first reading first-asis", mine("first-asis.alone.npy")),
              ("the first reading first-shuf", mine("first-shuf.alone.npy"))),
             (("five (on whole-6, five texts)", whole, five, os.path.join(args.alone, "ll", "five.alone.npy")),
              ("asis of stage 164 (on whole-6)", whole, os.path.join(args.before, "heads", "asis.pt"),
               old("asis.alone.npy")),
              ("shuf of stage 164 (on whole-6)", whole, os.path.join(args.before, "heads", "shuf.pt"),
               old("shuf.alone.npy")),
              ("asis2 (on first-asis)", here("first-asis"), here("asis2"), mine("asis2.alone.npy")),
              ("shuf2 (on first-shuf)", here("first-shuf"), here("shuf2"), mine("shuf2.alone.npy")))),
            ("the questions as in the school (find8 of stage 156, the page given)", "find",
             os.path.join(args.find, "states", "find"), given,
             (("the first reading whole-6 (five texts as they are)", os.path.join(args.find, "ll", "whole-6.find.npy")),),
             (("five (on whole-6, five texts)", whole, five, os.path.join(args.find, "ll", "five.find.npy")),
              ("asis of stage 164 (on whole-6)", whole, os.path.join(args.before, "heads", "asis.pt"),
               old("asis.find.npy")),
              ("shuf of stage 164 (on whole-6)", whole, os.path.join(args.before, "heads", "shuf.pt"),
               old("shuf.find.npy")),
              ("asis2 (on first-asis)", here("first-asis"), here("asis2"), mine("asis2.find.npy")),
              ("shuf2 (on first-shuf)", here("first-shuf"), here("shuf2"), mine("shuf2.find.npy"))))):
        points = states144.load(folder)
        words = point146.Words(points, counts)
        print("%s, the library of 900 MB: %d answers of the %s half" % (label, len(probes), args.part))
        for name, file in firsts:
            ll = np.load(file)
            print("    %-50s written %5.1f %%; the answer costs %5.2f bits" % ((name,) + first_alone(ll, probes)))
            print("        by the place of the question on its page in the school: %s" % places(
                probes, lambda some: first_alone(ll, some)[0]))
            for said, some in (("the first question of a page", [p for p in probes if p["nth"] == 0]),
                               ("the later questions", [p for p in probes if p["nth"] > 0])):
                print("        %-30s (%4d): written %5.1f %%; the answer costs %5.2f bits" % (
                    (said, len(some)) + first_alone(ll, some)))
        for name, first, path, file in readers:
            read = D.read(path, head_of(first), [(points, words, probes, np.load(file))])
            got[(name.split()[0], key)] = read
            print(D.show(name, D.numbers(read, probes)))
            print("        by the place of the question on its page in the school: %s" % places(
                probes, lambda some: D.numbers(read, some)[0]))
            for said, some in (("the first question of a page", [p for p in probes if p["nth"] == 0]),
                               ("the later questions", [p for p in probes if p["nth"] > 0])):
                line = D.numbers(read, some)
                print("        %-30s (%4d): written %5.1f %%; the answer costs %5.2f bits" % (
                    said, len(some), line[0], line[1]))
        del points, words
    later = [p for p in lone if p["nth"] > 0]
    start = [p for p in lone if p["nth"] == 0]
    a, s = got[("asis2", "alone")], got[("shuf2", "alone")]
    print("The same answers, asis2 and then shuf2 (the %s half)" % args.part)
    w, said_w = pair(a, s, lone)
    l, said_l = pair(a, s, later)
    print("  alone, all: %s" % said_w)
    print("  alone, the later questions: %s" % said_l)
    print("  alone, the first question of a page: %s" % pair(a, s, start)[1])
    print("  as in the school: %s" % pair(got[("asis2", "find")], got[("shuf2", "find")], given)[1])
    print("  alone, shuf2 and then five: %s" % pair(s, got[("five", "alone")], lone)[1])
    print("  alone, shuf of stage 164 and then shuf2: %s" % pair(got[("shuf", "alone")], s, lone)[1])
    if args.part != "test":
        return
    na, ns = D.numbers(a, lone), D.numbers(s, lone)
    word_w = ("a device taught whole without the hint of the place reads a question that stands alone better"
              if w >= 1.5 else
              "a device taught whole without the hint of the place does not read a question that stands alone better"
              if w < 0.5 else
              "a device taught whole without the hint of the place reads a question that stands alone a little better")
    word_l = ("the later questions are read better without the hint" if l >= 3.0 else
              "the later questions are not read better without the hint" if l < 1.0 else
              "the later questions are read a little better without the hint")
    print("The rules of README (the test half of the real questions, every question alone on its page)")
    print("  W: shuf2 on first-shuf (both readings taught where the place of a question says nothing) writes %.1f %% "
          "of the answers, asis2 on first-asis (the same school as it is) %.1f %% (%+.1f); the answer costs %.2f "
          "bits against %.2f; the first choice is right at %.1f %% against %.1f %%: %s" % (
              ns[0], na[0], w, ns[1], na[1], ns[2], na[2], word_w))
    la, ls = D.numbers(a, later), D.numbers(s, later)
    print("  L: of the %d questions that were not the first on their pages shuf2 writes %.1f %%, asis2 %.1f %% "
          "(%+.1f); %.2f bits against %.2f: %s" % (len(later), ls[0], la[0], l, ls[1], la[1], word_l))


if __name__ == "__main__":
    main()
