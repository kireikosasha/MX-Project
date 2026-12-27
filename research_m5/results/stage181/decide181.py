"""Stage 181: the decision.  The reader that gets nothing of the two readings was taught again with every state at
a word of the question taken from the text where the questions stand apart (apart); next to it stand the reader of
stage 177 that got the question read after the page (blind), the same reader taught again with another seed (again:
what a seed alone changes) and the reader of stage 177 reading the question apart untaught (cross).  The rule of
README is read on the dev half of the questions alone under their pages; only if the question may be read apart has
the new reader read the test half, and there it stands next to blind (stage 179), to the device with the pointers
(stage 175) and to the reference that writes by itself (stage 176).

    python decide181.py --data data --blind-dev ../stage177/data/answers/dev
                        --blind ../stage179/data/answers ../stage177/data/answers --base ../stage175/data/answers
                        --reference ../stage176/data --gold ../stage175/data/gold.json [--choose | --trial]

--choose: only the name of the reader taken (apart or none) is printed.  --trial: no rule is decided.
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

STEP = 2.0
CELL, READER, POINTERS = 1364441, 340722, 1019842 + 204706
TEXTS = (("alone", "the question alone under its page"), ("sole", "the question alone under the page a search found"))
WHO = (("blind", "blind: the question read after the page (stage 177)"),
       ("apart", "apart: taught with the question read apart"),
       ("again", "again: blind taught again with another seed"),
       ("cross", "cross: blind of stage 177 reads the question apart, untaught"))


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


def marks(rows):
    return pct([r["em"] for r in rows.values()]), pct([r["f1"] for r in rows.values()])


def chance(a, b):
    """How often a split at least as uneven as a against b comes by chance when both sides are equally likely."""
    n, k = a + b, min(a, b)
    if n == 0:
        return 1.0
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n)


def pair(new, old, a, b):
    us = sorted(new)
    assert us == sorted(old), "other questions"
    n = np.array([new[u]["em"] for u in us], dtype=bool)
    o = np.array([old[u]["em"] for u in us], dtype=bool)
    only_n, only_o = int((n & ~o).sum()), int((~n & o).sum())
    return pct(n) - pct(o), "both right %d, only %s %d, only %s %d, neither %d (such a split by chance: %.3f)" % (
        int((n & o).sum()), a, only_n, b, only_o, int((~n & ~o).sum()), chance(only_n, only_o))


def word(d, up, same, down):
    return up if d >= STEP else down if d <= -STEP else same


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--blind-dev", required=True, help="the folder with the dev answers of blind (stage 177)")
    ap.add_argument("--blind", nargs="+", required=True, help="folders where blind.TEXT.jsonl of both halves may be")
    ap.add_argument("--base", required=True, help="the folder with look.TEXT.jsonl of stage 175")
    ap.add_argument("--reference", required=True, help="the folder with gpt176.TEXT.jsonl")
    ap.add_argument("--gold", required=True)
    ap.add_argument("--choose", action="store_true")
    ap.add_argument("--trial", action="store_true")
    args = ap.parse_args()
    with open(args.gold) as fh:
        gold = json.load(fh)
    dev = {}
    texts = [t for t in TEXTS if os.path.exists(os.path.join(args.data, "answers", "dev", "apart.%s.jsonl" % t[0]))]
    assert texts and texts[0][0] == "alone", "apart has not answered the dev half"
    for text, _ in texts:
        dev[("blind", text)] = marked(os.path.join(args.blind_dev, "blind.%s.jsonl" % text), gold, "dev")
        for who in ("apart", "again", "cross", "made"):
            if who == "made":  # blind on the states that were made again
                path = os.path.join(args.data, "answers", "dev", "blind.%s.jsonl" % text)
            else:
                path = os.path.join(args.data, "answers", "dev", "%s.%s.jsonl" % (who, text))
            if os.path.exists(path):
                dev[(who, text)] = marked(path, gold, "dev")
                assert set(dev[(who, text)]) == set(dev[("blind", text)]), (who, text)
    z = marks(dev[("apart", "alone")])[0] - marks(dev[("blind", "alone")])[0]
    taken = "apart" if z > -STEP and not args.trial else "none"
    if args.choose:
        print(taken)
        return
    print("Stage 181: the question read apart from the page.  The device is the frozen cell and the third reader that "
          "gets nothing of the two readings (%d weights); every state it gets at a word of the question is taken from "
          "the text where the cell read the questions apart, with no page before them" % (CELL + READER))
    print()
    print("  the dev half (%d questions; the epoch of every reader was chosen on the questions alone under their "
          "pages), the exact match and F1, per cent:" % len(dev[("blind", "alone")]))
    for who, what in WHO:
        if (who, "alone") in dev:
            a = marks(dev[(who, "alone")])
            s = "on the page found %5.1f %5.1f" % marks(dev[(who, "sole")]) if (who, "sole") in dev else \
                "the page found is not read"
            print("    %-62s on its page %5.1f %5.1f, %s" % (what, a[0], a[1], s))
    for text, what in texts:
        print("    %s, apart against blind: %s" % (text, pair(dev[("apart", text)], dev[("blind", text)],
                                                               "apart", "blind")[1]))
        if ("made", text) in dev:  # the states of the cell on the text were made again for this stage
            old, new = dev[("blind", text)], dev[("made", text)]
            print("    %s, the states of the cell made again: blind gives the same answer at %d of %d questions "
                  "(the exact match %.1f %% against %.1f %%)" % (
                      text, sum(old[u]["answer"] == new[u]["answer"] for u in old), len(old), marks(new)[0],
                      marks(old)[0]))
    print()
    if args.trial:
        print("  a trial: no rule is decided, the test half is not read")
        return
    print("  Z: %s (apart %+.1f points of the exact match to blind on the dev half of the questions alone under "
          "their pages; the threshold is %.1f)" % (
              word(z, "read apart the question is answered better", "the question may be read apart from the page",
                   "the question has to be read after the page"), z, STEP))
    if ("again", "alone") in dev:
        g = marks(dev[("again", "alone")])[0] - marks(dev[("blind", "alone")])[0]
        print("  what a seed alone changes: again %+.1f points to blind; apart %+.1f points to again; %s" % (
            g, z - g, pair(dev[("again", "alone")], dev[("blind", "alone")], "again", "blind")[1]))
    if ("cross", "alone") in dev:
        c = marks(dev[("cross", "alone")])[0] - marks(dev[("blind", "alone")])[0]
        print("  untaught: the reader of stage 177 reads the question apart %+.1f points to itself (%s)" % (
            c, "it does not notice" if c > -STEP else "it has to be taught for it"))
    if taken == "none":
        print("  apart is not taken: the test half is not read")
        return
    print("  apart is taken and has read the test half:")
    for rule, (text, what) in zip("UV", texts):
        new = marked(os.path.join(args.data, "answers", "apart.%s.jsonl" % text), gold, "test")
        folder = [f for f in args.blind if os.path.exists(os.path.join(f, "blind.%s.jsonl" % text))]
        a = marks(new)
        print("    %s (%s), %d questions: apart -- the exact match %5.1f %%, F1 %5.1f %%; the answer is in reach at "
              "%.1f %%, the run begins where a right one does at %.1f %%" % (
                  text, what, len(new), a[0], a[1], pct([r["reach"] for r in new.values()]),
                  pct([r["begins"] for r in new.values()])))
        d = None
        if folder:
            old = marked(os.path.join(folder[0], "blind.%s.jsonl" % text), gold, "test")
            d, s = pair(new, old, "apart", "blind")
            print("        blind (the question after the page): %5.1f %5.1f; %s" % (marks(old) + (s,)))
        old = marked(os.path.join(args.base, "look.%s.jsonl" % text), gold, "test")
        print("        with the pointers (stage 175):       %5.1f %5.1f; %s" % (
            marks(old) + (pair(new, old, "apart", "the pointers")[1],)))
        old = marked(os.path.join(args.reference, "gpt176.%s.jsonl" % text), gold, "test")
        r, s = pair(new, old, "apart", "the reference")
        print("        the reference (GPT-2 small):         %5.1f %5.1f; %s" % (marks(old) + (s,)))
        if d is None:
            print("  %s: not decided -- blind has not read the test half of %s" % (rule, text))
        else:
            print("  %s: %s %s (apart %+.1f points of the exact match to blind on the test half; the threshold is "
                  "%.1f; to the reference %+.1f)" % (
                      rule, "on its own page" if text == "alone" else "on the page a search found",
                      word(d, "the answer is better with the question read apart",
                           "the answer does not need the question read after the page",
                           "the answer needs the question read after the page"), d, STEP, r))
    if len(texts) < len(TEXTS):
        print("  V: not decided -- the page a search found is not read (the disk was short)")
    print("  the weights: %d, %.0f times fewer than the reference has; the states of the cell at the words of a page "
          "do not depend on the question" % (CELL + READER, 124439808 / (CELL + READER)))


if __name__ == "__main__":
    main()
