"""Stage 179: the decision.  The device without the pointers -- the frozen cell and the third reader stage 177 taught
with nothing of the first and the second reading (blind) -- has read both halves of the questions that stand alone
under their pages and under the pages a search found.  Its answers are scored by the rules of SQuAD against every
answer people gave, next to the device of stage 175 (the same reader with the two readings) and to the reference
that writes by itself (stage 176); the rules of README are read on the test half.

    python decide179.py --blind data/answers --base ../stage175/data/answers --base-name look
                        --reference ../stage176/data --gold ../stage175/data/gold.json
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage175"))
from span175 import scores_of  # noqa: E402

STEP, SAME = 2.0, 3.0
CELL, READER, POINTERS = 1364441, 340722, 1019842 + 204706
TEXTS = (("alone", "the question alone under its page"), ("sole", "the question alone under the page a search found"))


def marked(path, gold, part):
    out = {}
    with open(path) as fh:
        for r in map(json.loads, fh):
            if r["part"] == part:
                r["em"], r["f1"] = scores_of(r["answer"], gold[r["uuid"]])
                assert r["uuid"] not in out
                out[r["uuid"]] = r
    return out


def pct(v):
    return 100.0 * float(np.mean(v)) if len(v) else float("nan")


def chance(a, b):
    """How often a split at least as uneven as a against b comes by chance when both sides are equally likely."""
    n, k = a + b, min(a, b)
    if n == 0:
        return 1.0
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n)


def pair(new, old, us, a, b):
    n = np.array([new[u]["em"] for u in us], dtype=bool)
    o = np.array([old[u]["em"] for u in us], dtype=bool)
    only_n, only_o = int((n & ~o).sum()), int((~n & o).sum())
    return pct(n) - pct(o), "both right %d, only %s %d, only %s %d, neither %d (such a split by chance: %.3f)" % (
        int((n & o).sum()), a, only_n, b, only_o, int((~n & ~o).sum()), chance(only_n, only_o))


def word(d, step, up, same, down):
    return up if d >= step else down if d <= -step else same


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blind", required=True, help="the folder with blind.alone.jsonl and blind.sole.jsonl")
    ap.add_argument("--base", required=True, help="the folder with the answers of stage 175")
    ap.add_argument("--base-name", default="look")
    ap.add_argument("--reference", required=True, help="the folder with gpt176.alone.jsonl and gpt176.sole.jsonl")
    ap.add_argument("--gold", required=True)
    args = ap.parse_args()
    with open(args.gold) as fh:
        gold = json.load(fh)
    got = {}
    for text, _ in TEXTS:
        for part in ("dev", "test"):
            got[("blind", text, part)] = marked(os.path.join(args.blind, "blind.%s.jsonl" % text), gold, part)
            got[("base", text, part)] = marked(
                os.path.join(args.base, "%s.%s.jsonl" % (args.base_name, text)), gold, part)
            assert set(got[("blind", text, part)]) == set(got[("base", text, part)]), (text, part)
        got[("ref", text, "test")] = marked(os.path.join(args.reference, "gpt176.%s.jsonl" % text), gold, "test")
        assert set(got[("ref", text, "test")]) == set(got[("base", text, "test")]), text

    def marks(who, text, part):
        rows = got[(who, text, part)].values()
        return pct([r["em"] for r in rows]), pct([r["f1"] for r in rows])

    print("Stage 179: the device without the pointers -- the frozen cell and the third reader that gets nothing of the "
          "first and the second reading (%d weights) -- next to the device of stage 175 (%d weights) and to the "
          "reference that writes by itself (GPT-2 small, 124.4 million)" % (CELL + READER, CELL + POINTERS + READER))
    print()
    print("  the dev half (the epoch of both readers was chosen here), the exact match and F1, per cent:")
    for text, what in TEXTS:
        b, o = marks("blind", text, "dev"), marks("base", text, "dev")
        print("    %-5s (%s), %d questions: without the pointers %5.1f %5.1f, with them %5.1f %5.1f (%+.1f)" % (
            text, what, len(got[("blind", text, "dev")]), b[0], b[1], o[0], o[1], b[0] - o[0]))
    print()
    print("  the test half:")
    d = {}
    for text, what in TEXTS:
        us = sorted(got[("blind", text, "test")])
        b, o, r = marks("blind", text, "test"), marks("base", text, "test"), marks("ref", text, "test")
        rows = got[("blind", text, "test")]
        print("    %s (%s), %d questions:" % (text, what, len(us)))
        print("        without the pointers: the exact match %5.1f %%, F1 %5.1f %%; the answer is in reach at %.1f %%, "
              "the run begins where a right one does at %.1f %%" % (
                  b[0], b[1], pct([rows[u]["reach"] for u in us]), pct([rows[u]["begins"] for u in us])))
        d[(text, "base")], s = pair(got[("blind", text, "test")], got[("base", text, "test")], us, "without", "with")
        print("        with the pointers:    the exact match %5.1f %%, F1 %5.1f %%; %s" % (o[0], o[1], s))
        d[(text, "ref")], s = pair(got[("blind", text, "test")], got[("ref", text, "test")], us, "without",
                                   "the reference")
        print("        the reference:        the exact match %5.1f %%, F1 %5.1f %%; %s" % (r[0], r[1], s))
    print()
    x = d[("alone", "base")]
    print("  N: on its own page %s (%+.1f points of the exact match to the device with them; the threshold is %.1f)" % (
        word(x, STEP, "the two readings are in the way of the answer", "the answer does without the two readings",
             "the answer needs the two readings"), x, STEP))
    x = d[("sole", "base")]
    print("  M: on the page a search found %s (%+.1f points; the threshold is %.1f)" % (
        word(x, STEP, "the two readings are in the way of the answer", "the answer does without the two readings",
             "the answer needs the two readings"), x, STEP))
    for rule, text, where in (("Q", "alone", "on its own page"), ("R", "sole", "on the page a search found")):
        x = d[(text, "ref")]
        print("  %s: %s the device without the pointers gives the answer %s the reference (%+.1f points of the exact "
              "match; the threshold is %.1f)" % (
                  rule, where, word(x, SAME, "more often than", "as often as", "less often than"), x, SAME))
    print("  the weights: %d without the pointers, %d with them, %.0f times fewer than the reference has" % (
        CELL + READER, CELL + POINTERS + READER, 124439808 / (CELL + READER)))


if __name__ == "__main__":
    main()
