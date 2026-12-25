"""Stage 160: the answers by the rules of README.  Second readers on the first reading whole-6: three (stage 155:
three school texts of real questions), five (stage 155: all five), holes (this stage: the three texts of three and a
text of holes -- questions made of the sentences themselves, text160.py) and alone (this stage: the text of holes
only, no question of a person).  They read the real questions with the page given: the valid megabyte of the school
(the library of 8.12 GB, as the school texts) and the way "given" of find8 of stage 156 (the library of 900 MB, as
the text of holes).

    python decide160.py --part dev
    python decide160.py            # the test half and the rules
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
    args = ap.parse_args()
    heads = os.path.join(R, "stage155", "data", "heads")
    ll155, ll156, ll158 = (os.path.join(R, s, "data", "ll") for s in ("stage155", "stage156", "stage158"))
    mine = os.path.join(args.data, "ll")
    readers = (("three", os.path.join(heads, "three.pt"), os.path.join(ll155, "three.squad-valid.npy"),
                os.path.join(ll158, "three.find.npy")),
               ("five", os.path.join(D.POINTERS, "five.pt"), os.path.join(ll155, "five.squad-valid.npy"),
                os.path.join(ll156, "five.find.npy")),
               ("holes", os.path.join(args.data, "heads", "holes.pt"), os.path.join(mine, "holes.squad-valid.npy"),
                os.path.join(mine, "holes.find.npy")),
               ("alone", os.path.join(args.data, "heads", "alone.pt"), os.path.join(mine, "alone.squad-valid.npy"),
                os.path.join(mine, "alone.find.npy")))
    firsts = (None, None, os.path.join(ll155, "whole-6.squad-valid.npy"), os.path.join(ll156, "whole-6.find.npy"))
    with open(args.probes) as fh:
        valid = [p for p in map(json.loads, fh) if p["split"] == "valid" and p["part"] == args.part]
    with open(os.path.join(args.find, "find-probes.jsonl")) as fh:
        given = [p for p in map(json.loads, fh) if p["cond"] == "given" and p["part"] == args.part]
    counts = point146.counts_of(args.counts)
    head = point146.head_of(args.first)[0]
    lines, alone = {}, {}
    for label, folder, probes, k in (
            ("the valid megabyte of the school, the library of 8.12 GB", args.valid, valid, 2),
            ("the same questions in find8 of stage 156, the library of 900 MB", os.path.join(args.find, "states", "find"),
             given, 3)):
        points = states144.load(folder)
        words = point146.Words(points, counts)
        print("the page is given; %s: %d answers of the %s half" % (label, len(probes), args.part))
        alone[k] = first_alone(np.load(firsts[k]), probes)
        print("    %-34s written %5.1f %%; the answer costs %5.2f bits" % (("the first reading alone",) + alone[k]))
        for r in readers:
            got = D.read(r[1], head, [(points, words, probes, np.load(r[k]))])
            lines[(r[0], k)] = D.numbers(got, probes)
            print(D.show(r[0], lines[(r[0], k)]))
            for said, pick in SIZES:
                some = [p for p in probes if pick(p)]
                print("        %-30s (%4d): written %5.1f %%" % (said, len(some), D.numbers(got, some)[0]))
        del points, words
    if args.part != "test":
        return
    a, b = lines[("holes", 2)], lines[("three", 2)]
    c, d = lines[("holes", 3)], lines[("three", 3)]
    diff = a[0] - b[0]
    word = ("the school of holes lifts the reading" if diff >= 1.5 else
            "the school of holes does not lift the reading" if diff < 0.5 else
            "the school of holes lifts the reading a little")
    print("The rules of README (the test half of the real questions, the page given)")
    print("  H: with the library of 8.12 GB holes writes %.1f %% of the answers and three %.1f %% (%+.1f); the answer "
          "costs %.2f bits against %.2f; the first choice is right at %.1f %% against %.1f %% (%+.1f): %s" % (
              a[0], b[0], diff, a[1], b[1], a[2], b[2], a[2] - b[2], word))
    print("     with the library of 900 MB: %.1f %% against %.1f %% (%+.1f); %.2f bits against %.2f; the first choice "
          "%.1f %% against %.1f %% (%+.1f)" % (c[0], d[0], c[0] - d[0], c[1], d[1], c[2], d[2], c[2] - d[2]))
    e, f = lines[("alone", 3)], alone[3][0]
    way = (e[0] - f) / (d[0] - f)
    word = ("holes alone teach the second reader more than a half of what the questions of people teach it"
            if way >= 0.5 else "holes alone do not teach the second reader" if way < 0.15 else
            "holes alone teach the second reader a part of what the questions of people teach it")
    print("  Z: with the library of 900 MB the first reading alone writes %.1f %% of the answers, alone (no question "
          "of a person in the school of the second reader) %.1f %%, three %.1f %%: alone goes %.2f of the way; the "
          "answer costs %.2f bits (the first reading alone %.2f, three %.2f); the first choice is right at %.1f %% "
          "(three %.1f %%): %s" % (f, e[0], d[0], way, e[1], alone[3][1], d[1], e[2], d[2], word))
    g = lines[("alone", 2)]
    print("     with the library of 8.12 GB: the first reading alone %.1f %%, alone %.1f %%, three %.1f %%; %.2f bits "
          "(three %.2f); the first choice %.1f %% (three %.1f %%)" % (alone[2][0], g[0], b[0], g[1], b[1], g[2], b[2]))


if __name__ == "__main__":
    main()
