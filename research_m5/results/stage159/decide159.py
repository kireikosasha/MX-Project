"""Stage 159: the answers by the rules of README.  The ready device (the cell, the first reading whole-6, the second
reader five) reads edit8 and known8 of text159.py: every question alone on its page, as it is (plain), with the
answer of another question written into the paragraph in place of its own (swap), with a made string there (made).

    python decide159.py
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
from decide145 import LN2  # noqa: E402

CONDS = ("plain", "swap", "made")
TEXTS = (("edit", "the pages the device was never taught on (the test half of the valid megabyte)"),
         ("known", "the pages the second reader was taught on (the school text 3)"))
KINDS = (("digit", "with a digit"), ("capital", "capitalised"), ("lower", "the rest"))


def word_of(share):
    return 2 if share >= 0.85 else 0 if share < 0.6 else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "data"))
    ap.add_argument("--first", default=os.path.join(D.POINTERS, "whole-6.pt"))
    ap.add_argument("--again", default=os.path.join(D.POINTERS, "five.pt"))
    ap.add_argument("--counts", default=os.path.join(HERE, "..", "stage146", "data", "word-counts.npz"))
    args = ap.parse_args()
    counts = point146.counts_of(args.counts)
    head = point146.head_of(args.first)[0]
    share = {}
    for text, said in TEXTS:
        with open(os.path.join(args.data, "%s-probes.jsonl" % text)) as fh:
            probes = list(map(json.loads, fh))
        points = states144.load(os.path.join(args.data, "states", text))
        words = point146.Words(points, counts)
        ll = np.load(os.path.join(args.data, "ll", "five.%s.npy" % text))
        got = D.read(args.again, head, [(points, words, probes, ll)])
        cell = {k: float(v.sum()) for k, v in decide144.sums_of(points.ll, probes).items()}
        del points, words
        by = {c: [p for p in probes if p["cond"] == c] for c in CONDS}
        assert [p["uuid"] for p in by["plain"]] == [p["uuid"] for p in by["swap"]] == [p["uuid"] for p in by["made"]]
        print("%s: %d questions, each alone on its page" % (said, len(by["plain"])))
        line = {}
        for c in CONDS:
            line[c] = D.numbers(got, by[c])
            alone = -float(np.mean([cell[(p["uuid"], c)] for p in by[c]])) / LN2
            none = np.array([got[(p["uuid"], c)][2] for p in by[c]])
            print(D.show(c, line[c]) + "; the cell alone pays %.2f bits; the middle weight of \"none of them\" is "
                  "%.3f" % (alone, float(np.median(none))))
        wrote = {c: np.array([got[(p["uuid"], c)][1] for p in by[c]]) for c in CONDS}
        for c in CONDS[1:]:
            both = int((wrote["plain"] & wrote[c]).sum())
            print("    of the %d answers written on the plain page %d are written on the page of %s too (%.1f %%); "
                  "%d are written only there" % (wrote["plain"].sum(), both, c,
                                                 100.0 * both / max(int(wrote["plain"].sum()), 1),
                                                 int((~wrote["plain"] & wrote[c]).sum())))
        for kind, label in KINDS:
            some = {c: [p for p in by[c] if p["kind"] == kind] for c in CONDS}
            print("    %-14s (%4d): written %s" % (label, len(some["plain"]), ", ".join(
                "%s %5.1f %%" % (c, D.numbers(got, some[c])[0]) for c in CONDS)))
        for label, pick in (("the answer stands once in the paragraph", lambda p: p["times"] == 1),
                            ("the answer stands there more than once", lambda p: p["times"] > 1),
                            ("answers of one word", lambda p: p["words"] == 1),
                            ("answers of two or three words", lambda p: 2 <= p["words"] <= 3),
                            ("longer answers", lambda p: p["words"] > 3)):
            some = {c: [p for p in by[c] if pick(p)] for c in CONDS}
            print("    %-40s (%4d): written %s" % (label, len(some["plain"]), ", ".join(
                "%s %5.1f %%" % (c, D.numbers(got, some[c])[0]) for c in CONDS)))
        share[text] = {c: line[c][0] / max(line["plain"][0], 1e-9) for c in CONDS[1:]}
        share[text]["lines"] = line
    print("The rules of README (the ready device: whole-6 and five; the library of 900 MB)")
    e, n, t = share["edit"]["swap"], share["edit"]["made"], share["known"]["swap"]
    lines = share["edit"]["lines"]
    print("  E: on a page it was never taught on the device writes %.1f %% of the answers swapped in and %.1f %% of the "
          "answers of the page as it is (%.2f of it); the answer costs %.2f bits against %.2f: %s" % (
              lines["swap"][0], lines["plain"][0], e, lines["swap"][1], lines["plain"][1],
              ("the device does not follow the page", "the device follows the page by a half",
               "the device follows the page")[word_of(e)]))
    print("  N: it writes %.1f %% of the made strings (%.2f of the plain page); the answer costs %.2f bits: %s" % (
        lines["made"][0], n, lines["made"][1],
        ("the device does not read what stands nowhere", "the device reads what stands nowhere by a half",
         "the device reads what stands nowhere as well")[word_of(n)]))
    lines = share["known"]["lines"]
    print("  T: on a page the reader was taught on it writes %.1f %% of the answers swapped in and %.1f %% of the "
          "answers it was taught (%.2f of it; made strings %.1f %%, %.2f): %s" % (
              lines["swap"][0], lines["plain"][0], t, lines["made"][0], share["known"]["made"],
              ("what was taught holds the old answer", "what was taught is in the way of the edit by a half",
               "what was taught is not in the way of the edit")[word_of(t)]))


if __name__ == "__main__":
    main()
