"""Stage 196, the larger library read when it is asked: the answers of the reader of stage 182 (not taught again) from
the pages two searches find among the 748 thousand pages of the library of stage 185, by the rules of SQuAD, next to
its answers among the paragraphs of SQuAD alone (stages 182, 194) and to the device of one page on the larger library
(stage 185); the rules of README.

    python decide196.py --data DIR --numbers wide.json --pages wlib-pages.jsonl --found DIR0 --gold gold.json \
        --own pair.jsonl [--trial]

DIR holds answers/pair.words.jsonl and answers/pair.seek.jsonl (pair182.py read: the answers from the first 1, 3, ...
pages found and from the page of the question alone); DIR0 holds found.words.jsonl and found.seek.jsonl of
wide196.py; --own is the file of answers of stage 182 (its answers from the page of the question alone have to come
out again: the cell reads those pages at the same place of the same text).  --trial: the dev half only, no rule.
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

HOLDS, DOWN, LIFTS, NOTHING = 3.0, 10.0, 3.0, 1.0
RULE = "3"
LAWS = (("words", "the search over the words alone"),
        ("seek", "the search by the words, the pieces of the words and the pairs of words"))
# the same reader among the 20446 paragraphs of SQuAD alone, the exact match and F1: the pages of the words alone
# (stage 182) and of the new search (stage 194)
BASE = {
    ("dev", "words"): {"own": (55.9, 63.4), "1": (42.5, 48.1), "3": (46.9, 52.9), "5": (47.3, 53.5)},
    ("dev", "seek"): {"own": (55.9, 63.4), "1": (45.9, 52.2), "3": (48.0, 54.1), "5": (48.3, 54.4)},
    ("test", "words"): {"own": (54.8, 63.5), "1": (42.7, 49.9), "3": (45.9, 53.4), "5": (45.5, 53.2)},
    ("test", "seek"): {"own": (54.8, 63.5), "1": (45.4, 52.6), "3": (46.5, 54.3), "5": (46.2, 53.9)},
}
# stage 185, the larger library, one page of the search over the words: the device of one page (the reader blind) and
# GPT-2 small that writes by itself (the test half only)
ONE = {"dev": (31.4, 37.1), "test": (32.3, 39.1)}
REFERENCE = (29.6, 37.8)


def pct(v):
    return 100.0 * float(np.mean(v)) if len(v) else float("nan")


def chance(a, b):
    """How often a split at least as uneven as a against b comes by chance when both sides are equally likely."""
    n, k = a + b, min(a, b)
    if n == 0:
        return 1.0
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n)


def rows(path, part):
    with open(path) as fh:
        return {str(r["uuid"]): r for r in map(json.loads, fh) if r["part"] == part}


def split(a, b, left, right):
    only_a, only_b = int((a * (1 - b)).sum()), int(((1 - a) * b).sum())
    return "both right %d, only %s %d, only %s %d (such a split by chance: %.3f)" % (
        int((a * b).sum()), left, only_a, right, only_b, chance(only_a, only_b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--numbers", required=True)
    ap.add_argument("--pages", required=True)
    ap.add_argument("--found", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--own", required=True)
    ap.add_argument("--trial", action="store_true")
    args = ap.parse_args()
    with open(args.gold) as fh:
        gold = json.load(fh)
    with open(args.numbers) as fh:
        numbers = json.load(fh)
    with open(args.pages) as fh:
        source = [json.loads(l)["source"] for l in fh]
    names = ["own"] + [str(k) for k in (1, 3, 5, 10) if k <= numbers["many"]]
    print("Stage 196: the larger library, read when it is asked -- the %d paragraphs of SQuAD and %d paragraphs of "
          "enwik9, %d pages; two searches with no weights find %d pages for a question each, the cell reads only the "
          "pages found (%d pages in %d texts, with the pages of the questions), the reader of stage 182 answers from "
          "them as it is" % (numbers["squad"], numbers["enwik9"], numbers["pages"], numbers["many"], numbers["read"],
                             numbers["texts"]))
    print()
    print("  the checks of the search: among the paragraphs of SQuAD alone the pages of stage 182 are found again "
          "for %d questions and those of stage 194 for %d; among all the pages the three pages of stage 185 for "
          "%s" % (
              numbers["same"]["words"], numbers["same"]["seek"], numbers["agree"]))
    em, right = {}, {}
    for part, title in (("dev", "the dev half"), ("test", "the test half")):
        if args.trial and part == "test":
            continue
        print()
        print("  %s:" % title)
        for level in ("base", "wide"):
            for law, what in LAWS:
                f = numbers["laws"][level][law].get(part)
                if f:
                    print("    %s, %s: the paragraph of the question is the first found for %.1f %% of the "
                          "questions, among the first 3 for %.1f %%, 10 for %.1f %%; the answer stands in the first "
                          "page for %.1f %%, in one of 3 for %.1f %%; the first page is a paragraph of enwik9 for "
                          "%.1f %%" % (
                              "the paragraphs of SQuAD alone" if level == "base" else "the larger library", what,
                              f["top1"], f["top3"], f["top10"], f["inside1"], f["inside3"], f["enwik1"]))
        was = rows(args.own, part)
        for law, what in LAWS:
            said = rows(os.path.join(args.data, "answers", "pair.%s.jsonl" % law), part)
            keys = sorted(said)
            assert keys and set(keys) == set(was), "the answers with %s, %s" % (law, part)
            with open(os.path.join(args.found, "found.%s.jsonl" % law)) as fh:
                pages = {r["uuid"]: r["found"] for r in map(json.loads, fh)}
            line = []
            for name in names:
                m = np.array([scores_of(said[u][name]["answer"], gold[u]) for u in keys],
                             dtype=np.float64).reshape(-1, 2)
                em[part, law, name], right[part, law, name] = pct(m[:, 0]), m[:, 0]
                line.append("%5.1f / %5.1f" % (pct(m[:, 0]), pct(m[:, 1])))
            same = sum(said[u]["own"]["answer"] == was[u]["own"]["answer"] for u in keys)
            silent = np.array([said[u][RULE]["none"] > math.log(0.5) for u in keys])
            took = np.array([source[pages[u][said[u][RULE]["page"]]] == "enwik9" for u in keys])
            later = np.array([said[u][RULE]["page"] > 0 for u in keys])
            r3 = right[part, law, RULE]
            print("    the larger library, %s, %d questions; the exact match / F1 from the page of the question "
                  "alone and from the first %s pages found:" % (what, len(keys), ", ".join(names[1:])))
            print("      the reader of stage 182: %s" % "   ".join(line))
            print("      among the paragraphs of SQuAD alone it gave: %s" % "   ".join(
                "%5.1f / %5.1f" % BASE[part, law][name] for name in names if name in BASE[part, law]))
            print("      the answers from the page of the question alone are those of stage 182 for %d of %d "
                  "questions; with %s pages it answers %.1f %% of the questions when it may say \"no answer\", right "
                  "at %.1f %% of them; it takes the answer from a paragraph of enwik9 for %.1f %% of the questions "
                  "(right at %.1f %% of these), from the second or the third page for %.1f %% (right at %.1f %%)" % (
                      same, len(keys), RULE, pct(~silent), pct(r3[~silent]), pct(took), pct(r3[took]), pct(later),
                      pct(r3[later])))
            home = np.array([said[u]["home"] for u in keys])
            for name in names[2:]:
                there = (home >= 0) & (home < int(name))
                own = there & (np.array([said[u][name]["page"] for u in keys]) == home)
                r = right[part, law, name]
                print("      %s pages: the page of the question is among them for %.1f %% of the questions; the "
                      "reader takes the answer from it at %.1f %% of these (right at %.1f %% of them), from another "
                      "page at %.1f %% (right at %.1f %%); where it is not among them the reader is right at "
                      "%.1f %%" % (name, pct(there), pct(own[there]), pct(r[own]), pct(~own[there]),
                                   pct(r[there & ~own]), pct(r[~there])))
        print("    the larger library, one page of the search over the words, the device of one page (stage 185): "
              "%.1f / %.1f" % ONE[part])
    print()
    if args.trial:
        print("  a trial: the test half is not read, no rule is decided")
        return
    words, seek, one = em["test", "words", RULE], em["test", "seek", RULE], em["test", "words", "1"]
    was = BASE["test", "words"][RULE][0]
    loss = was - words
    print("  G: with %s pages of the search over the words a library 37 times larger %s (%.1f %% of the questions of "
          "the test half against %.1f %% among the paragraphs of SQuAD alone, %+.1f points; at most %.1f is "
          "\"costs next to nothing\", %.1f and more is \"takes the answer down\")" % (
              RULE, "costs next to nothing" if loss <= HOLDS else (
                  "takes the answer down" if loss >= DOWN else "costs a part of the answers"), words, was, -loss,
              HOLDS, DOWN))
    d = words - one
    print("  K: on the larger library reading %s pages %s (%.1f %% against %.1f %% from the first page, %+.1f "
          "points; %.1f and more lifts, %.1f and less does not); %s" % (
              RULE, "lifts the answer" if d >= LIFTS else ("does not lift the answer" if d <= NOTHING else
                                                           "lifts the answer a little"), words, one, d, LIFTS,
              NOTHING, split(right["test", "words", RULE], right["test", "words", "1"], "%s pages" % RULE, "one")))
    d = seek - words
    print("  N: on the larger library the new search %s (%s pages: %.1f %% against %.1f %% with the search over the "
          "words, %+.1f points; %.1f and more lifts, %.1f and less does not; one page: %.1f %% against %.1f %%, "
          "%+.1f); %s" % (
              "lifts the answer" if d >= LIFTS else ("does not lift the answer" if d <= NOTHING else
                                                     "lifts the answer a little"), RULE, seek, words, d, LIFTS,
              NOTHING, em["test", "seek", "1"], one, em["test", "seek", "1"] - one,
              split(right["test", "seek", RULE], right["test", "words", RULE], "the new search", "the words")))
    best = max(((em["test", law, name], law, name) for law, _ in LAWS for name in names[1:]))
    print("  for reading: the device of one page gave %.1f %% on the larger library and GPT-2 small %.1f %% (stage "
          "185, one page of the search over the words); the reader of stage 182 with %s pages of the new search "
          "gives %.1f %% (%+.1f to the device of one page, %+.1f to GPT-2 small); the most it gives here is %.1f %% "
          "(%s, %s page%s); among the paragraphs of SQuAD alone it gave %.1f %% with %s pages of the new search" % (
              ONE["test"][0], REFERENCE[0], RULE, seek, seek - ONE["test"][0], seek - REFERENCE[0], best[0], best[1],
              best[2], "" if best[2] == "1" else "s", BASE["test", "seek"][RULE][0], RULE))


if __name__ == "__main__":
    main()
