"""Stage 156: the answers by the rules of README.  The device (the cell, the first reading whole-6, the second reader
five) reads the real questions of the school of stage 145 three ways (text156.py): after the paragraph of the question
(given: the control), after the paragraph a search with no weights found among all the paragraphs of SQuAD (all), and
among the paragraphs of the articles of the dev set (valid).  The measure is that of stage 146.

    python decide156.py --data data             # the test half
    python decide156.py --data data --part dev  # the dev half (the control decides whether the test half is read)
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for stage in ("stage148", "stage146", "stage145", "stage144"):
    sys.path.insert(0, os.path.join(HERE, "..", stage))
import decide144  # noqa: E402
import point146  # noqa: E402
import point148  # noqa: E402
import states144  # noqa: E402
from decide145 import line_of, show  # noqa: E402

POINTERS = os.path.join(HERE, "..", "..", "colab", "pointers")
# the device with the pages given and the library of 900 MB (README, stage 153): written, bits
KNOWN = {"dev": (33.3, 3.88), "test": (30.9, 4.26)}
WAYS = (("given", "the paragraph of the question is given"),
        ("all", "the paragraph is found among all the paragraphs of SQuAD"),
        ("valid", "the paragraph is found among the paragraphs of the articles of the dev set"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "data"))
    ap.add_argument("--first", default=os.path.join(POINTERS, "whole-6.pt"))
    ap.add_argument("--again", default=os.path.join(POINTERS, "five.pt"))
    ap.add_argument("--counts", default=os.path.join(HERE, "..", "stage146", "data", "word-counts.npz"))
    ap.add_argument("--part", default="test", choices=("test", "dev"))
    ap.add_argument("--trial", action="store_true", help="the library is not that of 900 MB: the control is not judged")
    args = ap.parse_args()
    first, again = (os.path.basename(p)[:-3] for p in (args.first, args.again))
    with open(os.path.join(args.data, "find-probes.jsonl")) as fh:
        rows = [p for p in map(json.loads, fh) if p["part"] == args.part]
    counts = point146.counts_of(args.counts)
    points = states144.load(os.path.join(args.data, "states", "find"))
    words = point146.Words(points, counts)
    head = point146.head_of(args.first)[0]
    reader, kept = point148.again_of(args.again)
    lls = {"the cell alone": points.ll,
           first: np.load(os.path.join(args.data, "ll", "%s.find.npy" % first)),
           again: np.load(os.path.join(args.data, "ll", "%s.find.npy" % again))}
    got = {}
    for way, said in WAYS:
        probes = [p for p in rows if p["cond"] == way]
        every = [(p["uuid"], p["cond"]) for p in probes]
        wordy = [(p["uuid"], p["cond"]) for p in probes if point146.IS_WORD[p["obj"].encode()[0]]]
        parts = (("the paragraph of the question was found", [p for p in probes if p["found"]]),
                 ("another paragraph, the answer stands in it", [p for p in probes if not p["found"] and p["inside"]]),
                 ("another paragraph, the answer is not in it", [p for p in probes if not p["inside"]]))
        print("%s: %d answers of the %s half on %d pages; the paragraph of the question for %.1f %%, a paragraph of "
              "its article for %.1f %%, a paragraph with the answer in it for %.1f %%" % (
                  said, len(probes), args.part, sum(p["nth"] == 0 for p in probes),
                  100.0 * np.mean([p["found"] for p in probes]), 100.0 * np.mean([p["article"] for p in probes]),
                  100.0 * np.mean([p["inside"] for p in probes])))
        for label, ll in lls.items():
            sums = decide144.sums_of(ll, probes)
            line = line_of(sums, every)
            text = show(label, line)
            if label == first:
                seen = point146.look(head, points, words, probes)
            elif label == again:
                seen = point148.look(head, reader, points, words, probes, kept["tau"])[1]
            else:
                seen = None
            if seen is not None:
                text += "; the first choice is the first word of the answer at %5.1f %% (of %d)" % (
                    100 * float(np.mean([seen[k][2] for k in wordy])), len(wordy))
            print(text)
            if label == again:
                got[way] = line
                for name, some in parts:
                    if some:
                        print(show("  %s (%d)" % (name, len(some)), line_of(sums, [(p["uuid"], p["cond"]) for p in some])))
    print("The rules of README (the %s half of the real questions, the library of 900 MB)" % args.part)
    w, b = got["given"][:2]
    known = KNOWN[args.part]
    ok = abs(w - known[0]) <= 0.5 and abs(b - known[1]) <= 0.03
    print("  the control: with the paragraph given the device writes %.1f %% and the answer costs %.2f bits; the same "
          "pages of the school with the library of 900 MB gave %.1f %% and %.2f: %s" % (
              w, b, known[0], known[1], "not judged (a trial)" if args.trial else "repeated" if ok else "not repeated"))
    share = got["all"][0] / max(w, 1e-9)
    word = "the search holds the reading" if share >= 2 / 3 else "the search does not hold the reading" if share < 1 / 3 \
        else "the search holds a half of the reading"
    print("  A: the paragraph found among all of SQuAD: written %.1f %% against %.1f %% with the paragraph given "
          "(%.2f of it), the answer costs %.2f bits against %.2f: %s" % (got["all"][0], w, share, got["all"][1], b, word))
    more = got["valid"][0] - got["all"][0]
    word = "a library ten times larger costs the reading" if more >= 4 else \
        "a library ten times larger costs the reading nothing" if more < 1.5 else "a library ten times larger costs a little"
    print("  B: the library of the articles of the questions against all of SQuAD: written %.1f %% against %.1f %% "
          "(%+.1f), the answer costs %.2f bits against %.2f: %s" % (
              got["valid"][0], got["all"][0], more, got["valid"][1], got["all"][1], word))


if __name__ == "__main__":
    main()
