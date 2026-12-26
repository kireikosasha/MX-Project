"""Stage 170: the answers by the rules of README.  The texts edit8 and known8 of stage 159 -- every question alone on
its page, as it is (plain), with the answer of another question written into the paragraph in place of its own
(swap), with a made string there (made) -- are read by two devices: the ready one (the first reading whole-6, the
second reader five), which must repeat stage 159, and the device taught on five school texts without the hint of the
place (first5 and shuf5 of stage 168).

    python decide170.py
"""
import argparse
import json
import os
import sys
from math import comb

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage158"))
import decide158 as D  # noqa: E402  (it puts the stages it needs on the path)
import decide144  # noqa: E402
import point146  # noqa: E402
import states144  # noqa: E402
from decide145 import LN2  # noqa: E402

CONDS = ("plain", "swap", "made")
TEXTS = (("edit", "the pages no device was taught on (the test half of the valid megabyte)"),
         ("known", "the pages both devices were taught on (the school text 3)"))
KINDS = (("digit", "with a digit"), ("capital", "capitalised"), ("lower", "the rest"))
OLD, NEW = "five", "shuf5"


def word_of(share):
    return 2 if share >= 0.85 else 0 if share < 0.6 else 1


def chance(a, b):
    """How often a fair coin splits a + b tosses at least this unevenly."""
    n, k = a + b, min(a, b)
    return min(1.0, 2.0 * sum(comb(n, i) for i in range(k + 1)) / 2.0 ** n) if n else 1.0


def rules(share, lines, pairs):
    """The lines of the rules: the shares of the new device, the points between the two devices on the swapped page."""
    e, n, t = share[(NEW, "edit")]["swap"], share[(NEW, "edit")]["made"], share[(NEW, "known")]["swap"]
    new, old = lines[(NEW, "edit")], lines[(OLD, "edit")]
    out = ["  E: on a page it was never taught on the new device writes %.1f %% of the answers swapped in and %.1f %% "
           "of the answers of the page as it is (%.2f of it; the ready device %.2f); the answer costs %.2f bits "
           "against %.2f: %s" % (
               new["swap"][0], new["plain"][0], e, share[(OLD, "edit")]["swap"], new["swap"][1], new["plain"][1],
               ("the new device does not follow the page", "the new device follows the page by a half",
                "the new device follows the page")[word_of(e)])]
    both, a, b, total = pairs[("edit", "swap")]
    d = 100.0 * (b - a) / total
    out.append("  A: the answers swapped in: the new device writes %.1f %%, the ready one %.1f %% (%+.1f points; only "
               "the ready one %d, only the new one %d; a split this uneven by chance: %.4f): %s" % (
                   new["swap"][0], old["swap"][0], d, a, b, chance(a, b),
                   "the new device writes the answer swapped in more often than the ready one" if d >= 1.5 else
                   "the new device writes the answer swapped in less often than the ready one" if d <= -1.5 else
                   "the new device writes the answer swapped in as often as the ready one"))
    out.append("  N: it writes %.1f %% of the made strings (%.2f of the plain page; the ready device %.2f); the answer "
               "costs %.2f bits: %s" % (
                   new["made"][0], n, share[(OLD, "edit")]["made"], new["made"][1],
                   ("the new device does not read what stands nowhere",
                    "the new device reads what stands nowhere by a half",
                    "the new device reads what stands nowhere as well")[word_of(n)]))
    new = lines[(NEW, "known")]
    out.append("  T: on a page it was taught on it writes %.1f %% of the answers swapped in and %.1f %% of the answers "
               "it was taught (%.2f of it; the ready device %.2f; made strings %.1f %%, %.2f): %s" % (
                   new["swap"][0], new["plain"][0], t, share[(OLD, "known")]["swap"], new["made"][0],
                   share[(NEW, "known")]["made"],
                   ("what was taught holds the old answer", "what was taught is in the way of the edit by a half",
                    "what was taught is not in the way of the edit")[word_of(t)]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "data"), help="states/TEXT and ll/NAME.TEXT.npy")
    ap.add_argument("--texts", default=os.path.join(HERE, "..", "stage159", "data"), help="TEXT-probes.jsonl")
    ap.add_argument("--before", default=os.path.join(HERE, "..", "stage159", "data", "ll"),
                    help="the readings of the ready device kept by stage 159 (five.TEXT.npy)")
    ap.add_argument("--heads", default=os.path.join(HERE, "..", "stage168", "data", "heads"))
    ap.add_argument("--counts", default=os.path.join(HERE, "..", "stage146", "data", "word-counts.npz"))
    args = ap.parse_args()
    devices = ((OLD, os.path.join(D.POINTERS, "whole-6.pt"), os.path.join(D.POINTERS, "five.pt"),
                "the ready device (whole-6 and five)"),
               (NEW, os.path.join(args.heads, "first5.pt"), os.path.join(args.heads, "shuf5.pt"),
                "the new device (first5 and shuf5 of stage 168)"))
    counts = point146.counts_of(args.counts)
    heads = {name: point146.head_of(first)[0] for name, first, _, _ in devices}
    share, lines, pairs = {}, {}, {}
    for text, said in TEXTS:
        with open(os.path.join(args.texts, "%s-probes.jsonl" % text)) as fh:
            probes = list(map(json.loads, fh))
        points = states144.load(os.path.join(args.data, "states", text))
        words = point146.Words(points, counts)
        cell = {k: float(v.sum()) for k, v in decide144.sums_of(points.ll, probes).items()}
        by = {c: [p for p in probes if p["cond"] == c] for c in CONDS}
        assert [p["uuid"] for p in by["plain"]] == [p["uuid"] for p in by["swap"]] == [p["uuid"] for p in by["made"]]
        print("%s: %d questions, each alone on its page" % (said, len(by["plain"])))
        wrote = {}
        for name, _, again, label in devices:
            ll = np.load(os.path.join(args.data, "ll", "%s.%s.npy" % (name, text)))
            note = ""
            if name == OLD:
                kept = os.path.join(args.before, "%s.%s.npy" % (name, text))
                if os.path.exists(kept):
                    note = ": its reading is the reading of stage 159 number for number" if np.array_equal(
                        ll, np.load(kept)) else ": ITS READING IS NOT THE READING OF STAGE 159"
                else:
                    note = ": the reading of stage 159 is not kept"
            got = D.read(again, heads[name], [(points, words, probes, ll)])
            print("  %s%s" % (label, note))
            line = {}
            for c in CONDS:
                line[c] = D.numbers(got, by[c])
                alone = -float(np.mean([cell[(p["uuid"], c)] for p in by[c]])) / LN2
                none = np.array([got[(p["uuid"], c)][2] for p in by[c]])
                print(D.show(c, line[c]) + "; the cell alone pays %.2f bits; the middle weight of \"none of them\" is "
                      "%.3f" % (alone, float(np.median(none))))
            wrote[name] = {c: np.array([got[(p["uuid"], c)][1] for p in by[c]]) for c in CONDS}
            w = wrote[name]
            for c in CONDS[1:]:
                both = int((w["plain"] & w[c]).sum())
                print("    of the %d answers written on the plain page %d are written on the page of %s too "
                      "(%.1f %%); %d are written only there" % (
                          w["plain"].sum(), both, c, 100.0 * both / max(int(w["plain"].sum()), 1),
                          int((~w["plain"] & w[c]).sum())))
            for kind, kind_label in KINDS:
                some = {c: [p for p in by[c] if p["kind"] == kind] for c in CONDS}
                print("    %-14s (%4d): written %s" % (kind_label, len(some["plain"]), ", ".join(
                    "%s %5.1f %%" % (c, D.numbers(got, some[c])[0]) for c in CONDS)))
            for pick_label, pick in (("answers of one word", lambda p: p["words"] == 1),
                                     ("answers of two or three words", lambda p: 2 <= p["words"] <= 3),
                                     ("longer answers", lambda p: p["words"] > 3)):
                some = {c: [p for p in by[c] if pick(p)] for c in CONDS}
                print("    %-40s (%4d): written %s" % (pick_label, len(some["plain"]), ", ".join(
                    "%s %5.1f %%" % (c, D.numbers(got, some[c])[0]) for c in CONDS)))
            share[(name, text)] = {c: line[c][0] / max(line["plain"][0], 1e-9) for c in CONDS[1:]}
            lines[(name, text)] = line
        del points, words
        print("  the same answers by two")
        for c in CONDS:
            a, b = wrote[OLD][c], wrote[NEW][c]
            only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
            pairs[(text, c)] = (int((a & b).sum()), only_a, only_b, len(a))
            print("    %-5s of %d answers both wrote %d, only the ready device %d, only the new one %d (the new one "
                  "%+.1f points; a split this uneven by chance: %.4f)" % (
                      c + ":", len(a), pairs[(text, c)][0], only_a, only_b, 100.0 * (only_b - only_a) / len(a),
                      chance(only_a, only_b)))
    print("The rules of README (the new device: first5 and shuf5; the library of 900 MB)")
    for line in rules(share, lines, pairs):
        print(line)


if __name__ == "__main__":
    main()
