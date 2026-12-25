"""Stage 158, a look after the result (not a rule): the judge apart from the reader.

The school of found pages taught the second reader found to know a page without the answer, and it cost found a part
of its reading.  A device can keep both: one second reader reads (three of stage 155, or five -- the ready device of
the notebook), the other one (found) only judges: its weight of "none of them" where the answer begins says whether
this page is to be answered from.

  the loop   the pages of a question in the order of the search; the judge takes the first one where its weight of
             "none of them" is below a threshold (the first page if there is none) and the reader reads it.  The
             threshold is chosen on the dev half by the written answers, then by the bits.  Also, with no threshold:
             the page where the judge's weight is the least.
  silence    the first page only: where the judge's weight of "none of them" is above a half, the device leaves the
             answer to the cell.  What an answer costs then, how many answers the device still answers and how many of
             those it writes, how many of the pages it leaves have no answer in them.

    python look158.py --part dev
    python look158.py            # the test half
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import decide158 as D  # noqa: E402  (it puts the stages it needs on the path)
import decide144  # noqa: E402
import point146  # noqa: E402
import states144  # noqa: E402
from decide145 import LN2  # noqa: E402

PAIRS = (("three", "three"), ("three", "found"), ("five", "five"), ("five", "found"), ("found", "found"))


def loop(judge, by, uuids, order, tau):
    """The first page in the order of the search where the judge's weight of "none of them" is below tau, the first
    page if there is none."""
    out = []
    for u in uuids:
        k = next((i for i, cond in enumerate(order) if judge[(u, cond)][2] < tau), 0)
        out.append(by[(u, order[k])])
    return out


def least(judge, by, uuids, order):
    """The page where the judge's weight of "none of them" is the least."""
    return [by[(u, min(order, key=lambda cond: judge[(u, cond)][2]))] for u in uuids]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="test", choices=("test", "dev"))
    ap.add_argument("--data", default=os.path.join(HERE, "data"))
    ap.add_argument("--find", default=os.path.join(HERE, "..", "stage156", "data"), help="the data of stage 156")
    ap.add_argument("--counts", default=os.path.join(HERE, "..", "stage146", "data", "word-counts.npz"))
    args = ap.parse_args()
    ll = lambda folder, name, text: os.path.join(folder, "ll", "%s.%s.npy" % (name, text))
    readers = (
        ("three", os.path.join(HERE, "..", "stage155", "data", "heads", "three.pt"),
         dict(find=ll(args.data, "three", "find"), more=ll(args.data, "three", "more"))),
        ("five", os.path.join(D.POINTERS, "five.pt"),
         dict(find=ll(args.find, "five", "find"), more=ll(args.data, "five", "more"))),
        ("found", os.path.join(args.data, "heads", "found.pt"),
         dict(find=ll(args.data, "found", "find"), more=ll(args.data, "found", "more"))))
    with open(os.path.join(args.find, "find-probes.jsonl")) as fh:
        find = list(map(json.loads, fh))
    with open(os.path.join(args.data, "more-probes.jsonl")) as fh:
        more = list(map(json.loads, fh))
    counts = point146.counts_of(args.counts)
    head = point146.head_of(os.path.join(D.POINTERS, "whole-6.pt"))[0]
    got, cell = {name: {} for name, _, _ in readers}, {}
    for folder, probes, text in ((os.path.join(args.find, "states", "find"), find, "find"),
                                 (os.path.join(args.data, "states", "more"), more, "more")):
        points = states144.load(folder)
        words = point146.Words(points, counts)
        for k, v in decide144.sums_of(points.ll, probes).items():
            cell[k] = float(v.sum())
        for name, path, lls in readers:
            got[name].update(D.read(path, head, [(points, words, probes, np.load(lls[text]))]))
        del points, words
    by = {(p["uuid"], p["cond"]): p for p in find + more}
    order = tuple(c for c in D.RANKS if c == "all" or any(p["cond"] == c for p in more))
    uuids = {part: [p["uuid"] for p in find if p["part"] == part and p["cond"] == "all"] for part in ("dev", "test")}
    key = lambda p: (p["uuid"], p["cond"])
    first = [by[(u, "all")] for u in uuids[args.part]]
    wrong = [p for p in first if not p["inside"]]

    print("the loop over up to %d pages, the %s half, %d answers (the threshold is chosen on the dev half%s)" % (
        len(order), args.part, len(first), ", so here it is seen on the answers it was chosen by"
        if args.part == "dev" else ""))
    for reader, judge in PAIRS:
        marks = []
        for tau in D.TAUS:
            line = D.numbers(got[reader], loop(got[judge], by, uuids["dev"], order, tau))
            marks.append((line[0], -line[1], -tau, tau))
        tau = max(marks)[3]
        took = loop(got[judge], by, uuids[args.part], order, tau)
        later = [p for p in took if p["cond"] != "all"]
        print("  %s reads, %s judges; the threshold %s:" % (
            reader, "itself" if judge == reader else judge, "none (always the first page)" if tau > 1 else "%.2f" % tau))
        print(D.show("  the first page", D.numbers(got[reader], first)))
        print(D.show("  up to %d pages" % len(order), D.numbers(got[reader], took)) + "; %d answers are taken from a "
              "later page, the answer stands in %d of those" % (len(later), sum(p["inside"] for p in later)))
        took = least(got[judge], by, uuids[args.part], order)
        later = [p for p in took if p["cond"] != "all"]
        print(D.show("  the page with the least \"none\"", D.numbers(got[reader], took)) + "; %d answers are taken "
              "from a later page, the answer stands in %d of those" % (len(later), sum(p["inside"] for p in later)))
        print(D.show("  if it took the first page with the answer",
                     D.numbers(got[reader], D.oracle(by, uuids[args.part], order))))

    print("silence on the first page, the %s half: where the judge's weight of \"none of them\" is above a half the "
          "answer is left to the cell; %d answers, %d pages without the answer" % (args.part, len(first), len(wrong)))
    for reader, judge in PAIRS:
        quiet = [p for p in first if got[judge][key(p)][2] > 0.5]
        loud = [p for p in first if not got[judge][key(p)][2] > 0.5]
        bits = -float(np.mean([cell[key(p)] if got[judge][key(p)][2] > 0.5 else got[reader][key(p)][0]
                               for p in first])) / LN2
        plain = D.numbers(got[reader], first)
        some = D.numbers(got[reader], loud)
        print("  %s reads, %s judges: the device answers %d answers (%.1f %%) and writes %.1f %% of them (the first "
              "choice is the first word at %.1f %%); of all the answers it writes %.1f %% (%.1f %% with no silence), "
              "%d written answers are lost; it leaves %d pages, %.1f %% of them have no answer, that is %.1f %% of the "
              "pages without the answer; the answer costs %.2f bits (%.2f with no silence)" % (
                  reader, "itself" if judge == reader else judge, len(loud), 100.0 * len(loud) / len(first), some[0],
                  some[2], 100.0 * sum(got[reader][key(p)][1] for p in loud) / len(first), plain[0],
                  sum(got[reader][key(p)][1] for p in quiet), len(quiet),
                  100.0 * float(np.mean([not p["inside"] for p in quiet])) if quiet else 0.0,
                  100.0 * sum(not p["inside"] for p in quiet) / max(len(wrong), 1), bits, plain[1]))


if __name__ == "__main__":
    main()
