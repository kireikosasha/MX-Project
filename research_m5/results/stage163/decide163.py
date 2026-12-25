"""Stage 163: the answers by the rules of README.  Second readers on the first reading whole-6: three and five
(stage 155: three and five school texts of real questions), holes alone (stage 160: a text of holes only), and those
of this stage -- cross (a text of questions made of sentences from elsewhere, text163.py; no question of a person),
few (a sixteenth of the first school text of real questions) and then (begins from cross, then is taught as few).
They read the real questions with the page given: the way "given" of find8 of stage 156 (the library of 900 MB, as
the text of this stage), and cross reads the valid megabyte of the school too (the library of 8.12 GB).  With no
rule (added after the naming, before the run): the readers of this stage and five read every question alone on its
page (alone8 of stage 162), where the place of a question says nothing about the place of its answer.

    python decide163.py --part dev
    python decide163.py            # the test half and the rules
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="test", choices=("test", "dev"))
    ap.add_argument("--data", default=os.path.join(HERE, "data"))
    ap.add_argument("--first", default=os.path.join(D.POINTERS, "whole-6.pt"))
    ap.add_argument("--counts", default=os.path.join(R, "stage146", "data", "word-counts.npz"))
    ap.add_argument("--valid", default=os.path.join(R, "stage145", "data", "states", "squad-valid"))
    ap.add_argument("--probes", default=os.path.join(R, "stage145", "data", "school-probes.jsonl"))
    ap.add_argument("--find", default=os.path.join(R, "stage156", "data"))
    ap.add_argument("--holes", default=os.path.join(R, "stage160", "data"), help="the reader of holes alone")
    ap.add_argument("--alone", default=os.path.join(R, "stage162", "data"), help="alone8, its states and probes")
    args = ap.parse_args()
    heads = os.path.join(R, "stage155", "data", "heads")
    ll155, ll156, ll158 = (os.path.join(R, s, "data", "ll") for s in ("stage155", "stage156", "stage158"))
    mine, his = os.path.join(args.data, "ll"), os.path.join(args.holes, "ll")
    here = lambda name: os.path.join(args.data, "heads", name + ".pt")
    # (name, the reader, its reading of the valid megabyte or None, its reading of find8)
    readers = (("three", os.path.join(heads, "three.pt"), os.path.join(ll155, "three.squad-valid.npy"),
                os.path.join(ll158, "three.find.npy")),
               ("five", os.path.join(D.POINTERS, "five.pt"), os.path.join(ll155, "five.squad-valid.npy"),
                os.path.join(ll156, "five.find.npy")),
               ("holes alone", os.path.join(args.holes, "heads", "alone.pt"),
                os.path.join(his, "alone.squad-valid.npy"), os.path.join(his, "alone.find.npy")),
               ("cross", here("cross"), os.path.join(mine, "cross.squad-valid.npy"),
                os.path.join(mine, "cross.find.npy")),
               ("few", here("few"), None, os.path.join(mine, "few.find.npy")),
               ("then", here("then"), None, os.path.join(mine, "then.find.npy")))
    firsts = (None, None, os.path.join(ll155, "whole-6.squad-valid.npy"), os.path.join(ll156, "whole-6.find.npy"))
    with open(args.probes) as fh:
        valid = [p for p in map(json.loads, fh) if p["split"] == "valid" and p["part"] == args.part]
    with open(os.path.join(args.find, "find-probes.jsonl")) as fh:
        given = [p for p in map(json.loads, fh) if p["cond"] == "given" and p["part"] == args.part]
    counts = point146.counts_of(args.counts)
    head = point146.head_of(args.first)[0]
    lines, alone = {}, {}
    for label, folder, probes, k in (
            ("the questions in find8 of stage 156, the library of 900 MB", os.path.join(args.find, "states", "find"),
             given, 3),
            ("the valid megabyte of the school, the library of 8.12 GB", args.valid, valid, 2)):
        points = states144.load(folder)
        words = point146.Words(points, counts)
        print("the page is given; %s: %d answers of the %s half" % (label, len(probes), args.part))
        alone[k] = first_alone(np.load(firsts[k]), probes)
        print("    %-34s written %5.1f %%; the answer costs %5.2f bits" % (("the first reading alone",) + alone[k]))
        for r in readers:
            if r[k] is None:
                continue
            got = D.read(r[1], head, [(points, words, probes, np.load(r[k]))])
            lines[(r[0], k)] = D.numbers(got, probes)
            print(D.show(r[0], lines[(r[0], k)]))
            for said, pick in SIZES:
                some = [p for p in probes if pick(p)]
                print("        %-30s (%4d): written %5.1f %%" % (said, len(some), D.numbers(got, some)[0]))
        del points, words
    lone = (("five", os.path.join(D.POINTERS, "five.pt"), os.path.join(args.alone, "ll", "five.alone.npy")),
            ("cross", here("cross"), os.path.join(mine, "cross.alone.npy")),
            ("few", here("few"), os.path.join(mine, "few.alone.npy")),
            ("then", here("then"), os.path.join(mine, "then.alone.npy")))
    whole = os.path.join(mine, "whole-6.alone.npy")
    if all(os.path.exists(f) for f in [whole] + [r[2] for r in lone]):
        with open(os.path.join(args.alone, "alone-probes.jsonl")) as fh:
            probes = [p for p in map(json.loads, fh) if p["part"] == args.part]
        points = states144.load(os.path.join(args.alone, "states", "alone"))
        words = point146.Words(points, counts)
        print("no rule: every question alone on its page (alone8 of stage 162), the library of 900 MB: %d answers of "
              "the %s half" % (len(probes), args.part))
        print("    %-34s written %5.1f %%; the answer costs %5.2f bits" % (
            ("the first reading alone",) + first_alone(np.load(whole), probes)))
        for name, path, ll in lone:
            got = D.read(path, head, [(points, words, probes, np.load(ll))])
            print(D.show(name, D.numbers(got, probes)))
            print("        by the place of the question on its page in the school: %s" % ", ".join(
                "%d: %.1f %%" % (nth + 1, D.numbers(got, [p for p in probes if p["nth"] == nth])[0])
                for nth in range(5)))
        del points, words
    else:
        print("no rule: the questions alone (alone8 of stage 162) are not read")
    if args.part != "test":
        return
    f, d = alone[3][0], lines[("three", 3)]
    c, h = lines[("cross", 3)], lines[("holes alone", 3)]
    way = (c[0] - f) / (d[0] - f)
    word = ("sentences from elsewhere alone teach the second reader more than a half of what the questions of people "
            "teach it" if way >= 0.5 else "sentences from elsewhere alone do not teach the second reader"
            if way < 0.15 else
            "sentences from elsewhere alone teach the second reader a part of what the questions of people teach it")
    print("The rules of README (the test half of the real questions, the page given, the library of 900 MB)")
    print("  X: the first reading alone writes %.1f %% of the answers, cross (no question of a person in the school "
          "of the second reader) %.1f %%, three %.1f %%: cross goes %.2f of the way (holes alone of stage 160: %.1f "
          "%%, %.2f of the way); the answer costs %.2f bits (the first reading alone %.2f, three %.2f); the first "
          "choice is right at %.1f %% (three %.1f %%): %s" % (
              f, c[0], d[0], way, h[0], (h[0] - f) / (d[0] - f), c[1], alone[3][1], d[1], c[2], d[2], word))
    g, b = lines[("cross", 2)], lines[("three", 2)]
    print("     with the library of 8.12 GB: the first reading alone %.1f %%, cross %.1f %%, three %.1f %%; %.2f bits "
          "(three %.2f); the first choice %.1f %% (three %.1f %%)" % (alone[2][0], g[0], b[0], g[1], b[1], g[2], b[2]))
    t, w = lines[("then", 3)], lines[("few", 3)]
    diff = t[0] - w[0]
    word = ("a school without a teacher saves the questions of people" if diff >= 1.5 else
            "a school without a teacher does not save the questions of people" if diff < 0.5 else
            "a school without a teacher saves the questions of people a little")
    print("  B: few (a sixteenth of a school text of real questions) writes %.1f %% of the answers, then (cross "
          "first, the same sixteenth after it) %.1f %% (%+.1f); the answer costs %.2f bits against %.2f; the first "
          "choice is right at %.1f %% against %.1f %% (%+.1f); few goes %.2f of the way from the first reading alone "
          "to three, then %.2f: %s" % (
              w[0], t[0], diff, t[1], w[1], t[2], w[2], t[2] - w[2], (w[0] - f) / (d[0] - f),
              (t[0] - f) / (d[0] - f), word))


if __name__ == "__main__":
    main()
