"""Stage 194: the reader of three pages with the new search -- the rule of README.

    python decide194.py --numbers data/found.json --answers data/answers/pair.jsonl \
        --base ../stage182/data/answers/pair.jsonl --blind ../stage177/data/answers/blind.sole.jsonl \
        --reference ../stage176/data/gpt176.sole.jsonl --gold ../stage175/data/gold.json

--answers is what the reader of stage 182 gives from the pages of the new search (the words, the pieces of words,
the pairs of words), --base what it gave from the pages of the search over the words alone (stage 182), --blind the
reader of one page with the question after the page on the first page of the words alone (sole8), --reference GPT-2
small there (the test half).  The answers are scored as SQuAD scores them (span175.scores_of).  --trial: only the
dev half, no rule is read.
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

LIFTS, NOTHING = 3.0, 1.0
MANY = ("1", "3", "5", "10")
RULE = "3"
CELL, READER, REFERENCE = 1364441, 340723, 124439808


def pct(v):
    return 100.0 * float(np.mean(v)) if len(v) else float("nan")


def chance(a, b):
    """How often a split at least as uneven as a against b comes by chance when both sides are equally likely."""
    n, k = a + b, min(a, b)
    if n == 0:
        return 1.0
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n)


def rows_of(path, part):
    with open(path) as fh:
        return {str(r["uuid"]): r for r in map(json.loads, fh) if r["part"] == part}


def plain(path, part):
    return {u: r["answer"] for u, r in rows_of(path, part).items()}


def pair(name, a, b, left, right):
    both, only_a, only_b = int((a * b).sum()), int((a * (1 - b)).sum()), int(((1 - a) * b).sum())
    return "%s: both right %d, only %s %d, only %s %d, neither %d (such a split by chance: %.3f)" % (
        name, both, left, only_a, right, only_b, len(a) - both - only_a - only_b, chance(only_a, only_b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--numbers", required=True)
    ap.add_argument("--answers", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--blind", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--trial", action="store_true")
    args = ap.parse_args()
    with open(args.numbers) as fh:
        numbers = json.load(fh)
    with open(args.gold) as fh:
        gold = json.load(fh)
    print("Stage 194: the reader of three pages with the new search -- the pages of a question are found among %d "
          "paragraphs of SQuAD by BM25 over the words, the pieces of %d signs of the words (x %.2f) and the pairs of "
          "words (x %.2f); the device is the frozen cell and the reader of stage 182 over a question and pages (%d "
          "weights), not taught again; the library and the questions are read once, before the search" % (
              numbers["pages"], numbers["piece"], numbers["pieces"], numbers["pairs"], CELL + READER))
    print()
    print("  the check -- the search over the words alone finds the first page of stage 182 for %d of %d questions, "
          "all its ten pages for %d" % (numbers["first"], numbers["questions"], numbers["whole"]))
    kept = {}
    for part in (("dev",) if args.trial else ("dev", "test")):
        new, old = rows_of(args.answers, part), rows_of(args.base, part)
        keys = sorted(old)
        assert sorted(new) == keys and keys, "the reader has not answered the questions of stage 182"
        print()
        print("  the %s half (%d questions):" % (part, len(keys)))
        for law, what in (("words", "the words alone (stage 182)"), ("seek", "the words, the pieces and the pairs")):
            f = numbers["laws"][law][part]
            print("    the search by %s: the page of the question is the first found for %5.1f %%, among the first 3 "
                  "for %5.1f %%, 5 for %5.1f %%, 10 for %5.1f %%" % (
                      what, f["top1"], f["top3"], f["top5"], f["top10"]))
        same = sum(new[k]["own"]["answer"] == old[k]["own"]["answer"] for k in keys)
        print("    the check of the reading -- from the page of the question alone the reader gives the same answer "
              "as in stage 182 for %d of %d questions" % (same, len(keys)))

        def marks(rows, name):
            m = np.array([scores_of(rows[k][name]["answer"], gold[k]) for k in keys], dtype=np.float64).reshape(-1, 2)
            return m[:, 0], m[:, 1]

        em, f1 = {}, {}
        for name in MANY + ("own",):
            em["old", name], f1["old", name] = marks(old, name)
            em["new", name], f1["new", name] = marks(new, name)
        print("    the exact match / F1 against every answer people gave, per cent; its own page: %.1f / %.1f" % (
            pct(em["old", "own"]), pct(f1["old", "own"])))
        for name in MANY:
            print("      the first %2s pages found: the words alone %.1f / %.1f, the new search %.1f / %.1f (%+.1f "
                  "points of the exact match)" % (name, pct(em["old", name]), pct(f1["old", name]),
                                                  pct(em["new", name]), pct(f1["new", name]),
                                                  pct(em["new", name]) - pct(em["old", name])))
        there = np.array([0 <= new[k]["home"] < int(RULE) for k in keys])
        was = np.array([0 <= old[k]["home"] < int(RULE) for k in keys])
        print("    the page of the question is among the first %s for %d questions (it was for %d); the reader with "
              "%s pages of the new search is right at %.1f %% of them and at %.1f %% of the other %d" % (
                  RULE, int(there.sum()), int(was.sum()), RULE, pct(em["new", RULE][there]),
                  pct(em["new", RULE][~there]), int((~there).sum())))
        print("    " + pair("the first %s pages, the words alone and the new search" % RULE, em["old", RULE],
                            em["new", RULE], "the words", "the new search"))
        kept[part] = dict(em=em, keys=keys)

    if args.trial:
        print()
        print("  a trial: no rule is read, the search has not said the test half and the reader has not read it")
        return
    part = "test"
    em, keys = kept[part]["em"], kept[part]["keys"]
    gain = pct(em["new", RULE]) - pct(em["old", RULE])
    print()
    if gain >= LIFTS:
        word = "lifts the reader of three pages"
    elif gain <= NOTHING:
        word = "does not lift the reader of three pages"
    else:
        word = "lifts the reader of three pages a little"
    print("  T: the search by pieces of words %s (%.1f %% of the answers against %.1f %% with the pages of the words "
          "alone, %+.1f points of the exact match; %.1f points and more lifts, up to %.1f does not)" % (
              word, pct(em["new", RULE]), pct(em["old", RULE]), gain, LIFTS, NOTHING))
    others = []
    for name, path in (("the reader of one page on the first page of the words alone (blind, sole8)", args.blind),
                       ("GPT-2 small on that page (%d weights)" % REFERENCE, args.reference)):
        said = plain(path, part)
        assert sorted(said) == keys, name
        m = np.array([scores_of(said[k], gold[k])[0] for k in keys], dtype=np.float64)
        others.append("%s %.1f %% (%+.1f points)" % (name, pct(m), pct(em["new", RULE]) - pct(m)))
    print("  for reading: the device with three pages of the new search gives %.1f %% of the answers; %s; with one "
          "page of the new search the same reader gives %.1f %% (%+.1f to one page of the words alone), with ten "
          "%.1f %%" % (pct(em["new", RULE]), "; ".join(others), pct(em["new", "1"]),
                       pct(em["new", "1"]) - pct(em["old", "1"]), pct(em["new", "10"])))


if __name__ == "__main__":
    main()
