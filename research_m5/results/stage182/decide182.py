"""Stage 182: the decision.  The cell has read a library of every page of SQuAD once and the questions apart; a
reader over a question and the pages a search found for it (pair182.py) answers from the first 1, 3, 5, 10 pages
found and from the page of the question alone.  Its answers stand next to those of the reader that got the question
after its page (blind: stage 177 on the dev half, stage 179 on the test half), of the reader with the question
read apart (apart, stage 181), of the device with the pointers (look, stage 175) and of the reference that writes by
itself (GPT-2 small, stage 176), each of which read one page.  The rules of README are read on the test half.

    python decide182.py --answers DATA/answers --dev ../stage177/data/answers/dev ../stage181/data/answers/dev
                        --test ../stage179/data/answers ../stage177/data/answers ../stage181/data/answers
                               ../stage175/data/answers ../stage176/data
                        --gold ../stage175/data/gold.json [--many 3] [--trial]

--trial: only the dev half, no rule is decided.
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

STEP, WIDE = 2.0, 3.0
CELL, READER = 1364441, 340723
REFERENCE = 124439808
OTHERS = (("blind", "blind: the question after the page (stages 177, 179)"),
          ("apart", "apart: the question read apart (stage 181)"),
          ("look", "the device with the pointers (stage 175)"),
          ("gpt176", "the reference: GPT-2 small writes by itself (stage 176)"))
TEXTS = (("alone", "its own page"), ("sole", "the first page found"))


def pct(v):
    return 100.0 * float(np.mean(v)) if len(v) else float("nan")


def chance(a, b):
    """How often a split at least as uneven as a against b comes by chance when both sides are equally likely."""
    n, k = a + b, min(a, b)
    if n == 0:
        return 1.0
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n)


def split(new, old, a, b):
    us = sorted(new)
    assert us == sorted(old), "other questions"
    n = np.array([new[u][0] for u in us], dtype=bool)
    o = np.array([old[u][0] for u in us], dtype=bool)
    only_n, only_o = int((n & ~o).sum()), int((~n & o).sum())
    return pct(n) - pct(o), "both right %d, only %s %d, only %s %d, neither %d (such a split by chance: %.3f)" % (
        int((n & o).sum()), a, only_n, b, only_o, int((~n & ~o).sum()), chance(only_n, only_o))


def others_of(folders, gold, part):
    """What the readers of one page gave: {(who, text): {uuid: (exact match, F1)}}, the first folder that has it."""
    out = {}
    for who, _ in OTHERS:
        for text, _ in TEXTS:
            for folder in folders:
                path = os.path.join(folder, "%s.%s.jsonl" % (who, text))
                if (who, text) in out or not os.path.exists(path):
                    continue
                with open(path) as fh:
                    rows = [r for r in map(json.loads, fh) if r["part"] == part]
                if rows:
                    out[(who, text)] = {r["uuid"]: scores_of(r["answer"], gold[r["uuid"]]) for r in rows}
    return out


def table(rows, gold, names, others, part):
    """The lines of one half; gives {name: {uuid: (exact match, F1)}}."""
    got = {}
    print("  the %s half, %d questions; the exact match and F1, per cent:" % (part, len(rows)))
    for name in names:
        m = {r["uuid"]: scores_of(r[name]["answer"], gold[r["uuid"]]) for r in rows}
        got[name] = m
        said = np.array([r[name]["none"] <= math.log(0.5) for r in rows])  # "no answer" gets no more than a half
        right = np.array([m[r["uuid"]][0] for r in rows], dtype=bool)
        if name == "own":
            what, there = "its own page alone", pct([r["reach_own"] for r in rows])
        else:
            k = int(name)
            what = "the first page found" if k == 1 else "the first %d pages found" % k
            there = pct([any(r["reach"][:k]) for r in rows])
        late = "" if name in ("own", "1") else "; the answer is taken from a later page at %.1f %%, right at %.1f %% of them" % (
            pct([r[name]["page"] > 0 for r in rows]), pct([m[r["uuid"]][0] for r in rows if r[name]["page"] > 0]))
        print("    %-26s %5.1f %5.1f; a run that is the answer is there at %.1f %%; it answers %.1f %% of the questions "
              "when it may say \"no answer\", right at %.1f %% of them%s" % (
                  what + ":", pct(right), pct([m[r["uuid"]][1] for r in rows]), there, pct(said), pct(right[said]),
                  late))
    for (who, text), m in sorted(others.items(), key=lambda kv: [w for w, _ in OTHERS].index(kv[0][0])):
        mine = got["own" if text == "alone" else "1"]
        if sorted(m) != sorted(mine):
            continue
        print("    %-58s %-21s %5.1f %5.1f; the library read once against it: %s" % (
            dict(OTHERS)[who] + ",", dict(TEXTS)[text] + ":", pct([v[0] for v in m.values()]),
            pct([v[1] for v in m.values()]), split(mine, m, "the library", who)[1]))
    return got


def word(d, step, up, same, down):
    return up if d >= step else down if d <= -step else same


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True, help="the folder with dev/pair.jsonl and, after the run, pair.jsonl")
    ap.add_argument("--dev", nargs="+", required=True, help="folders with the dev answers of the readers of one page")
    ap.add_argument("--test", nargs="+", required=True, help="folders with their answers of both halves")
    ap.add_argument("--gold", required=True)
    ap.add_argument("--many", type=int, default=3, help="the pages the rules are read with")
    ap.add_argument("--trial", action="store_true")
    args = ap.parse_args()
    with open(args.gold) as fh:
        gold = json.load(fh)
    path = os.path.join(args.answers, "pair.jsonl")
    if args.trial or not os.path.exists(path):
        path = os.path.join(args.answers, "dev", "pair.jsonl")
    with open(path) as fh:
        rows = [json.loads(l) for l in fh]
    names = ["own"] + sorted((k for k in rows[0] if k.isdigit()), key=int)
    assert str(args.many) in names and "1" in names
    print("Stage 182: a library read once.  The device is the frozen cell and a reader over a question and pages "
          "(%d weights, %.0f times fewer than the reference has); the cell reads every page once, before any "
          "question, and every question once, apart from the pages" % (CELL + READER, REFERENCE / (CELL + READER)))
    print()
    dev = [r for r in rows if r["part"] == "dev"]
    table(dev, gold, names, others_of(args.dev, gold, "dev"), "dev")
    test = [r for r in rows if r["part"] == "test"]
    if args.trial or not test:
        print()
        print("  a trial: no rule is decided, the test half is not read")
        return
    print()
    others = others_of(args.test, gold, "test")
    got = table(test, gold, names, others, "test")
    many = str(args.many)
    print()
    if ("blind", "sole") in others:
        d, s = split(got["1"], others[("blind", "sole")], "the library", "blind")
        print("  H: %s (the first page found, the library read once %+.1f points of the exact match to the reader that "
              "got the question after the page; the threshold is %.1f; %s)" % (
                  word(d, STEP, "the library read once answers better", "the library read once holds the answer",
                       "the library read once loses the answer"), d, STEP, s))
    else:
        print("  H: not decided -- blind has not read the test half of the page a search found")
    d, s = split(got[many], got["1"], "%s pages" % many, "one page")
    print("  K: %s (the first %s pages found %+.1f points of the exact match to the first one; the threshold is %.1f; "
          "%s)" % (word(d, STEP, "reading more pages lifts the answer", "reading more pages changes little",
                        "reading more pages is in the way"), many, d, STEP, s))
    if ("gpt176", "sole") in others:
        d, s = split(got[many], others[("gpt176", "sole")], "the device", "the reference")
        print("  E: %s (the device with the first %s pages found %+.1f points of the exact match to the reference "
              "with the first page found; the threshold is %.1f; %s)" % (
                  word(d, WIDE, "the device answers more often than the reference",
                       "the device answers as often as the reference",
                       "the device answers less often than the reference"), many, d, WIDE, s))
    else:
        print("  E: not decided -- no answers of the reference")


if __name__ == "__main__":
    main()
