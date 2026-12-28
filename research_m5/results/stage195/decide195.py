"""Stage 195, the notebook of the library read once: the answers of the readers by the rules of SQuAD next to the
numbers of the processor, and the rules of README.

    python decide195.py --data WORK --keep CELL.keep --readers pair [seek deep] [--trial]

WORK is the folder of library195.sh: answers/READER.LIST.jsonl (LIST: words -- the pages the search over the words
alone found, seek -- the pages of the search by the words, the pieces of the words and the pairs of words; a line
holds the answers from the first 1, 3, 5, 10 pages found and from the page of the question alone), gold.json,
found.json (the numbers of the two searches), logs/teach-READER.log.  --trial: only the dev half is read, no rule
is decided.
"""
import argparse
import json
import math
import os
import re
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage175"))
from span175 import scores_of  # noqa: E402

REPEATS, HELPS, OFTEN = 2.0, 2.0, 3.0
CELL = "enwik8__rotate124-foreign-s256-depth2-dm-256-e33.keep"  # the cell of the device
MANY = ("1", "3", "5", "10")
RULE = "3"
# the processor, the exact match and F1 of the reader of stage 182 (pair): the pages of the words alone (stage 182)
# and the pages of the new search (stage 194); "own" is the page of the question alone
NAMES = ("own", "1", "3", "5", "10")
SEEN = {
    ("dev", "words"): ((55.9, 63.4), (42.5, 48.1), (46.9, 52.9), (47.3, 53.5), (48.0, 53.9)),
    ("dev", "seek"): ((55.9, 63.4), (45.9, 52.2), (48.0, 54.1), (48.3, 54.4), (48.3, 54.2)),
    ("test", "words"): ((54.8, 63.5), (42.7, 49.9), (45.9, 53.4), (45.5, 53.2), (45.8, 53.4)),
    ("test", "seek"): ((54.8, 63.5), (45.4, 52.6), (46.5, 54.3), (46.2, 53.9), (45.9, 53.7)),
}
SEEN = {key: dict(zip(NAMES, value)) for key, value in SEEN.items()}
# the processor, the search: the page of the question is the first found, among the first 3, 5, 10 -- per cent
SEARCH = {("dev", "words"): (69.9, 83.0, 87.0, 91.7), ("dev", "seek"): (76.1, 86.8, 90.8, 93.6),
          ("test", "words"): (73.1, 84.7, 87.6, 91.3), ("test", "seek"): (78.2, 88.9, 91.5, 94.0)}
# GPT-2 small (124.4 M weights) taught in the same school, writing by itself from the first page the search over the
# words found (stage 176), and the reader of one page with the question after the page there (stages 177, 179)
REFERENCE, BLIND = (40.4, 50.2), (43.5, 51.6)
LISTS = (("words", "the pages of the search over the words alone"),
         ("seek", "the pages of the search by the words, the pieces of the words and the pairs of words"))
BIGGER = ("seek", "deep")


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


def found(pattern, path, default=None):
    if not os.path.exists(path):
        return default
    with open(path, errors="replace") as fh:
        got = re.findall(pattern, fh.read())
    return got[-1] if got else default


def split(a, b, left, right):
    only_a, only_b = int((a * (1 - b)).sum()), int(((1 - a) * b).sum())
    return "both right %d, only %s %d, only %s %d (such a split by chance: %.3f)" % (
        int((a * b).sum()), left, only_a, right, only_b, chance(only_a, only_b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--keep", required=True)
    ap.add_argument("--readers", nargs="+", required=True)
    ap.add_argument("--trial", action="store_true")
    args = ap.parse_args()
    with open(os.path.join(args.data, "gold.json")) as fh:
        gold = json.load(fh)
    with open(os.path.join(args.data, "found.json")) as fh:
        numbers = json.load(fh)
    k = torch.load(args.keep, weights_only=True, map_location="cpu")
    cell = sum(v.numel() for v in k["model"].values() if v.is_floating_point())
    own = os.path.basename(args.keep) == CELL
    logs = os.path.join(args.data, "logs")
    print("Stage 195: a library read once, made from public files -- the cell reads every page once, before any "
          "question, and every question once, apart from the pages; a search with no weights finds pages, a reader "
          "over the kept states gives the answer as a run of a page or says that there is no answer")
    print()
    print("  the cell: %s, %d weights, its state is %d wide%s" % (
        os.path.basename(args.keep), cell, k["hidden"],
        "" if own else " -- not the cell of the device: the numbers of the processor below are those of dm-256"))
    minutes = os.path.join(logs, "minutes.txt")
    if os.path.exists(minutes):
        with open(minutes) as fh:
            a, b = fh.read().split()
        print("  the library: %d pages; the tables of the cell took %s minutes, the cell read the questions and the "
              "library in %s minutes, once" % (numbers["pages"], a, b))
    weights = {}
    for r in args.readers:
        log = os.path.join(logs, "teach-%s.log" % r)
        weights[r] = int(found(r"a reader of (\d+) weights", log, 0))
        print("    %-5s a reader of %d weights (kept epoch %s; taught on %s with the pages of %s), the device %d "
              "weights; %s ms a question for 11 pages" % (
                  r + ":", weights[r], found(r"teach done: kept epoch (\d+ of \d+)", log, "?"),
                  found(r"PAIR182 teach on (\S+)", log, "?"), "the words alone" if r == "pair" else "the new search",
                  cell + weights[r],
                  found(r"; ([\d.]+) ms a question", os.path.join(logs, "read-%s-seek.log" % r), "?")))
    em, right = {}, {}
    for part, title in (("dev", "the dev half (the epoch of a reader is chosen here)"), ("test", "the test half")):
        if args.trial and part == "test":
            continue
        print()
        print("  %s:" % title)
        for law, what in LISTS:
            f = numbers["laws"][law].get(part)
            if f:
                print("    %s: the page of the question is the first found for %.1f %% of the questions, among the "
                      "first 3 for %.1f %%, 5 for %.1f %%, 10 for %.1f %% (on the processor %.1f, %.1f, %.1f, "
                      "%.1f)" % ((what, f["top1"], f["top3"], f["top5"], f["top10"]) + SEARCH[part, law]))
        for law, what in LISTS:
            readers = [r for r in args.readers
                       if os.path.exists(os.path.join(args.data, "answers", "%s.%s.jsonl" % (r, law)))]
            if not readers:
                continue
            said = {r: rows(os.path.join(args.data, "answers", "%s.%s.jsonl" % (r, law)), part) for r in readers}
            keys = sorted(set.intersection(*(set(s) for s in said.values())))
            assert keys and all(len(s) == len(keys) for s in said.values()), "the answers with %s, %s" % (law, part)
            print("    %s, %d questions; the exact match / F1 from the page of the question alone and from the first "
                  "1, 3, 5, 10 pages found:" % (what, len(keys)))
            for r in readers:
                line = []
                for name in NAMES:
                    m = np.array([scores_of(said[r][u][name]["answer"], gold[u]) for u in keys],
                                 dtype=np.float64).reshape(-1, 2)
                    em[part, law, r, name], right[part, law, r, name] = pct(m[:, 0]), m[:, 0]
                    line.append("%5.1f / %5.1f" % (pct(m[:, 0]), pct(m[:, 1])))
                silent = np.array([said[r][u][RULE]["none"] > math.log(0.5) for u in keys])
                print("      %-5s %s; with %s pages it answers %.1f %% of the questions when it may say \"no "
                      "answer\", right at %.1f %% of them" % (r + ":", "   ".join(line), RULE, pct(~silent),
                                                              pct(right[part, law, r, RULE][~silent])))
            print("      on the processor (the reader pair, the cell dm-256): %s" % "   ".join(
                "%5.1f / %5.1f" % SEEN[part, law][name] for name in NAMES))
    print()
    if args.trial:
        print("  a trial: the test half is not read, no rule is decided")
        return
    if "pair" in args.readers and own:
        seen = [(name, em["test", "words", "pair", name], SEEN["test", "words"][name][0]) for name in ("1", RULE)]
        print("  H: the numbers of the processor are %s (pair on the test half with the pages of the words alone: "
              "%s; the threshold is %.1f points)" % (
                  "repeated" if all(abs(m - s) <= REPEATS for _, m, s in seen) else "not repeated",
                  ", ".join("%s page%s %.1f %% against %.1f %%" % (n, "" if n == "1" else "s", m, s)
                            for n, m, s in seen), REPEATS))
    elif "pair" in args.readers:
        print("  H is not read: the cell is not the cell of the device")
    else:
        print("  H is not read: pair is not taught")
    bigger = [r for r in args.readers if r in BIGGER]
    if "pair" in args.readers and bigger:
        best = max(bigger, key=lambda r: em["dev", "seek", r, RULE])
        d = em["dev", "seek", best, RULE] - em["dev", "seek", "pair", RULE]
        print("  K: a reader taught longer with the pages of the new search %s (%s against pair, %s pages of the new "
              "search: %+.1f points of the exact match on the dev half, %+.1f on the test half; the threshold is "
              "%.1f); the test half: %s" % (
                  "helps" if d >= HELPS else ("hinders" if d <= -HELPS else "changes little"), best, RULE, d,
                  em["test", "seek", best, RULE] - em["test", "seek", "pair", RULE], HELPS,
                  split(right["test", "seek", best, RULE], right["test", "seek", "pair", RULE], best, "pair")))
    else:
        print("  K is not read: only pair is taught (seek and deep are taught on a graphics card)")
    taken = max(args.readers, key=lambda r: (em["dev", "seek", r, RULE], -args.readers.index(r)))
    m = em["test", "seek", taken, RULE]
    d = m - REFERENCE[0]
    print("  E: the device (%s, %d weights, %s pages of the new search) answers %s the reference (%.1f %% of the "
          "questions of the test half against %.1f %% of GPT-2 small, 124.4 M weights, that writes the answer by "
          "itself from the first page the search over the words found -- its number of the processor, stage 176; "
          "%+.1f points, the threshold is %.1f)" % (
              taken, cell + weights[taken], RULE,
              "more often than" if d >= OFTEN else ("less often than" if d <= -OFTEN else "as often as"), m,
              REFERENCE[0], d, OFTEN))
    print("  for reading: the reader of one page that gets the question after the page gave %.1f %% on the first "
          "page of the words alone (stages 177, 179); %s from its own page alone gives %.1f %%, from one page of the "
          "new search %.1f %%, from ten %.1f %%" % (
              BLIND[0], taken, em["test", "seek", taken, "own"], em["test", "seek", taken, "1"],
              em["test", "seek", taken, "10"]))


if __name__ == "__main__":
    main()
