"""Stage 156, a look after the result (not a rule): does the device know that the page it was given is the wrong one?
At the place where an answer begins the pointer gives a weight to "none of the candidates" -- the share of the answer
it leaves to the cell.  Here: that weight after both readings on the pages where the paragraph of the question was
found and on the pages where the answer does not stand at all; how well the weight tells the two apart (the chance
that a wrong page gets more of it than a right one); and what the answers would cost if on the pages without the
answer the device left the answer to the cell alone.

    python look156.py --data data --part dev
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
from decide145 import LN2  # noqa: E402

POINTERS = os.path.join(HERE, "..", "..", "colab", "pointers")


def apart(low, high):
    """The chance that a value of high is above a value of low (ties count a half)."""
    low, high = np.sort(np.asarray(low)), np.asarray(high)
    below = np.searchsorted(low, high, side="left")
    same = np.searchsorted(low, high, side="right") - below
    return float((below + 0.5 * same).sum() / (len(low) * len(high)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "data"))
    ap.add_argument("--part", default="dev", choices=("test", "dev"))
    args = ap.parse_args()
    with open(os.path.join(args.data, "find-probes.jsonl")) as fh:
        rows = [p for p in map(json.loads, fh) if p["part"] == args.part]
    counts = point146.counts_of(os.path.join(HERE, "..", "stage146", "data", "word-counts.npz"))
    points = states144.load(os.path.join(args.data, "states", "find"))
    words = point146.Words(points, counts)
    head = point146.head_of(os.path.join(POINTERS, "whole-6.pt"))[0]
    reader, kept = point148.again_of(os.path.join(POINTERS, "five.pt"))
    ll = np.load(os.path.join(args.data, "ll", "five.find.npy"))
    for way in ("all", "valid"):
        probes = [p for p in rows if p["cond"] == way]
        one, two = point148.look(head, reader, points, words, probes, kept["tau"])
        key = lambda p: (p["uuid"], p["cond"])
        right = [p for p in probes if p["found"]]
        wrong = [p for p in probes if not p["inside"]]
        print("%s, the %s half: %d answers; the paragraph of the question on %d pages, no answer in the paragraph on %d" % (
            way, args.part, len(probes), len(right), len(wrong)))
        for label, seen in (("after the first reading", one), ("after both readings", two)):
            a, b = np.array([seen[key(p)][0] for p in right]), np.array([seen[key(p)][0] for p in wrong])
            print("  %s the weight of \"none of them\" where the answer begins: on the right pages the middle one is "
                  "%.3f (above a half at %.1f %%), on the pages without the answer %.3f (above a half at %.1f %%); a "
                  "page without the answer gets more of it than a right one at %.1f %%" % (
                      label, np.median(a), 100 * (a > 0.5).mean(), np.median(b), 100 * (b > 0.5).mean(),
                      100 * apart(a, b)))
        mine = decide144.sums_of(ll, probes)
        cell = decide144.sums_of(points.ll, probes)
        cost = lambda sums, some: -float(np.mean([sums[key(p)].sum() for p in some])) / LN2
        mixed = [cell[key(p)].sum() if not p["inside"] else mine[key(p)].sum() for p in probes]
        print("  the answer costs %.2f bits; on the pages without the answer the device pays %.2f bits, the cell alone "
              "%.2f; if the device left those answers to the cell, the answer would cost %.2f bits" % (
                  cost(mine, probes), cost(mine, wrong), cost(cell, wrong), -float(np.mean(mixed)) / LN2))


if __name__ == "__main__":
    main()
