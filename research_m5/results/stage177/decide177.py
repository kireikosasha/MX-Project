"""Stage 177: the decision.  The reader stage 175 took (the base) and the four readers taught with one thing changed
(run177.sh: blind, first, random, deep) are scored by the rules of SQuAD on the dev half of the questions that stand
alone under their pages; the rules of README are read there.  A reader is taken only if it is better than the base
there by the threshold, and only the reader taken has read the test half.

    python decide177.py --data data --base look --base-data ../stage175/data --gold gold.json [--choose | --trial]

--choose: only the name of the reader taken (or none) is printed.  --trial: no rule is decided.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage175"))
from span175 import scores_of  # noqa: E402

STEP = 2.0
NAMES = (("blind", "nothing of the first and the second reading is given"),
         ("first", "only the questions that stand first under their pages"),
         ("random", "as many questions, taken at random"),
         ("deep", "two layers"))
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


def marks(rows):
    return pct([r["em"] for r in rows.values()]), pct([r["f1"] for r in rows.values()])


def word(d, up, same, down):
    return up if d >= STEP else down if d <= -STEP else same


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--base", required=True, help="the reader stage 175 took")
    ap.add_argument("--base-data", required=True, help="the folder data of stage 175")
    ap.add_argument("--gold", required=True)
    ap.add_argument("--choose", action="store_true")
    ap.add_argument("--trial", action="store_true")
    args = ap.parse_args()
    with open(args.gold) as fh:
        gold = json.load(fh)
    dev = {}
    for text, _ in TEXTS:
        dev[(args.base, text)] = marked(os.path.join(args.base_data, "answers", "%s.%s.jsonl" % (args.base, text)), gold, "dev")
        for name, _ in NAMES:
            dev[(name, text)] = marked(os.path.join(args.data, "answers", "dev", "%s.%s.jsonl" % (name, text)), gold, "dev")
            assert args.trial or set(dev[(name, text)]) == set(dev[(args.base, text)]), "%s answered other questions (%s)" % (name, text)
    em = {name: marks(dev[(name, "alone")]) for name in [args.base] + [n for n, _ in NAMES]}
    best = max((n for n, _ in NAMES), key=lambda n: em[n])
    taken = best if em[best][0] - em[args.base][0] >= STEP and not args.trial else "none"
    if args.choose:
        print(taken)
        return
    print("Stage 177: what the third reading stands on -- the reader stage 175 took, taught with one thing changed")
    print()
    print("  the dev half (the exact match and F1, per cent; alone: %d questions, the page a search found: %d):" % (
        len(dev[(args.base, "alone")]), len(dev[(args.base, "sole")])))
    for name, what in ((args.base, "the base: the reader stage 175 took"),) + NAMES:
        a, s = marks(dev[(name, "alone")]), marks(dev[(name, "sole")])
        print("    %-6s alone %5.1f %5.1f   found %5.1f %5.1f   (%s; %d and %d answers)" % (
            name, a[0], a[1], s[0], s[1], what, len(dev[(name, "alone")]), len(dev[(name, "sole")])))
    if args.trial:
        print("  a trial: no rule is decided, the test half is not read")
        return
    b = em[args.base][0]
    print()
    d = em["blind"][0] - b
    print("  P: %s (blind %+.1f points of the exact match to the base; the threshold is %.1f)" % (
        word(d, "the two readings are in the way of the third", "the third reading does without the two readings",
             "the third reading stands on the two readings"), d, STEP))
    d = em["first"][0] - em["random"][0]
    print("  L: the layout of the deed %s (first %+.1f points to random, the same number of questions)" % (
        word(d, "helps", "changes little", "hurts"), d))
    d = b - em["random"][0]
    print("  S: %s (the base %+.1f points to random)" % (
        word(d, "the whole school gives more than a part of it", "a part of the school gives as much as the whole",
             "the whole school gives less than a part of it"), d))
    d = em["deep"][0] - b
    print("  W: a second layer %s (deep %+.1f points to the base)" % (word(d, "helps", "changes little", "hurts"), d))
    print("  T: %s (the best of the four on the dev half is %s, %+.1f points to the base; the threshold is %.1f)" % (
        "%s is taken and reads the test half" % taken if taken != "none" else
        "no reader is taken, the reader of stage 175 stays and the test half is not read", best, em[best][0] - b, STEP))
    if taken == "none":
        return
    print()
    print("  the test half, the reader taken (%s) next to the base (%s):" % (taken, args.base))
    for text, what in TEXTS:
        new = marked(os.path.join(args.data, "answers", "%s.%s.jsonl" % (taken, text)), gold, "test")
        old = marked(os.path.join(args.base_data, "answers", "%s.%s.jsonl" % (args.base, text)), gold, "test")
        assert set(new) == set(old), "the reader taken answered other questions (%s)" % text
        us = sorted(new)
        n_em = np.array([new[u]["em"] for u in us], dtype=bool)
        o_em = np.array([old[u]["em"] for u in us], dtype=bool)
        print("    %s (%s), %d questions: the exact match %5.1f %% against %5.1f %% (%+.1f), F1 %5.1f %% against "
              "%5.1f %%; both right %d, only %s %d, only %s %d" % (
                  text, what, len(us), pct(n_em), pct(o_em), pct(n_em) - pct(o_em), marks(new)[1], marks(old)[1],
                  int((n_em & o_em).sum()), taken, int((n_em & ~o_em).sum()), args.base, int((~n_em & o_em).sum())))


if __name__ == "__main__":
    main()
