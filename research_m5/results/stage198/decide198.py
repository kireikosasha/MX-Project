"""Stage 198, a school on the pages of the larger library: the answers of the reader of stage 182 as it is and
taught further (tune198.py) on questions of the schools with the pages the new search finds for them among the 748
thousand pages, by the rules of SQuAD; the rules of README.

    python decide198.py --data DIR --logs LOGS --numbers school.json --pages slib-pages.jsonl --found found.jsonl \
        --gold gold.json --was pair.seek.jsonl [--trial]

DIR holds answers/start.jsonl, answers/tune3.jsonl, answers/tune5.jsonl (pair182.py read: the answers from the first
1, 3, 5 pages found and from the page of the question alone); LOGS the logs of tune198.py; --was is the file of
answers of stage 196 with the pages of the new search (the same reader, the same pages, read by the cell at other
places of other texts).  What is compared on the test half is chosen on the dev half: the reader taught further and
the number of pages (3 or 5) that answer the dev half best, against the reader as it is with its best number of
pages.  --trial: the dev half only, no rule.
"""
import argparse
import json
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for name in ("stage175", "stage196"):
    sys.path.insert(0, os.path.join(HERE, "..", name))
from span175 import scores_of  # noqa: E402
from decide196 import pct, rows, split  # noqa: E402

LIFTS, NOTHING, KEPT = 3.0, 1.0, 2.0
START = "start"
TUNED = (("tune3", "taught further on 3 pages"), ("tune5", "taught further on 5 pages"))
READERS = ((START, "the reader of stage 182 as it is"),) + TUNED
NAMES = ("own", "1", "3", "5")
MANY = ("3", "5")


def epochs_of(path):
    """The lines of the epochs of tune198.py and the epoch it kept."""
    said, kept = [], None
    if os.path.exists(path):
        with open(path) as fh:
            for line in fh:
                m = re.search(r"epoch (\d+)[ ,].*the exact match ([0-9.]+) %, F1 ([0-9.]+) % of \d+ answers", line)
                if m:
                    said.append((int(m.group(1)), float(m.group(2)), float(m.group(3))))
                m = re.search(r"TUNE198 done: kept epoch (\d+) of (\d+)", line)
                if m:
                    kept = (int(m.group(1)), int(m.group(2)))
    return said, kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--logs", required=True)
    ap.add_argument("--numbers", required=True)
    ap.add_argument("--pages", required=True)
    ap.add_argument("--found", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--was", required=True)
    ap.add_argument("--trial", action="store_true")
    args = ap.parse_args()
    with open(args.gold) as fh:
        gold = json.load(fh)
    with open(args.numbers) as fh:
        numbers = json.load(fh)
    with open(args.pages) as fh:
        source = [json.loads(l)["source"] for l in fh]
    with open(args.found) as fh:
        pages = {r["uuid"]: r["found"] for r in map(json.loads, fh)}
    s = numbers["school"]
    print("Stage 198: a school on the pages of the larger library -- %d questions of the schools (of %d) with the "
          "first %d pages the new search finds for each among %d pages; the cell reads %d pages in %d texts (%d of "
          "them for the two halves of the test); the reader of stage 182 is taught further from the weights it has"
          % (s["questions"], numbers["taught"], numbers["many"], numbers["pages"], numbers["read"], numbers["texts"],
             numbers["read_halves"]))
    print()
    print("  the school: the paragraph of the question is the first found for %.1f %% of its questions, among the "
          "first 3 for %.1f %%, %d for %.1f %%; the answer stands in one of the first 3 pages for %.1f %%, of %d for "
          "%.1f %%; of the pages %.1f %% are paragraphs of enwik9; the check of the search: the pages of stage 196 "
          "are found again for %s of %d questions of the dev half" % (
              s["top1"], s["top3"], numbers["many"], s["top"], s["inside3"], numbers["many"], s["inside"],
              s["enwik"], numbers["same"], numbers["checked"]))
    for name, what in TUNED:
        said, kept = epochs_of(os.path.join(args.logs, "tune-%s.log" % name))
        print("  %s: the dev half after the epochs %s; kept: %s" % (
            what, ", ".join("%d: %.1f / %.1f" % e for e in said) if said else "no log",
            "epoch %d of %d" % kept if kept else "nothing"))
    em, f1, right, said = {}, {}, {}, {}
    for part, title in (("dev", "the dev half"), ("test", "the test half")):
        if args.trial and part == "test":
            continue
        print()
        print("  %s:" % title)
        was = rows(args.was, part)
        for reader, what in READERS:
            got = rows(os.path.join(args.data, "answers", "%s.jsonl" % reader), part)
            keys = sorted(got)
            assert keys and set(keys) == set(was), "the answers of %s, %s" % (reader, part)
            said[part, reader] = got
            line = []
            for name in NAMES:
                m = np.array([scores_of(got[u][name]["answer"], gold[u]) for u in keys],
                             dtype=np.float64).reshape(-1, 2)
                em[part, reader, name], f1[part, reader, name] = pct(m[:, 0]), pct(m[:, 1])
                right[part, reader, name] = m[:, 0]
                line.append("%5.1f / %5.1f" % (pct(m[:, 0]), pct(m[:, 1])))
            if reader == START:
                print("    %d questions; the exact match / F1 from the page of the question alone and from the "
                      "first 1, 3, 5 pages found:" % len(keys))
            print("      %-32s %s" % (what + ":", "   ".join(line)))
            if reader == START:
                there = []
                for name in NAMES:
                    m = np.array([scores_of(was[u][name]["answer"], gold[u]) for u in keys],
                                 dtype=np.float64).reshape(-1, 2)
                    there.append("%5.1f / %5.1f" % (pct(m[:, 0]), pct(m[:, 1])))
                print("      %-32s %s" % ("the same reader in stage 196:", "   ".join(there)))
                print("      the answers of the reader as it is are those of stage 196 for %s of %d questions "
                      "(the page alone, 1, 3, 5 pages)" % (
                          ", ".join(str(sum(got[u][name]["answer"] == was[u][name]["answer"] for u in keys))
                                    for name in NAMES), len(keys)))
        keys = sorted(said[part, START])
        home = np.array([said[part, START][u]["home"] for u in keys])
        for reader, what in READERS:
            got = said[part, reader]
            for name in MANY:
                there = (home >= 0) & (home < int(name))
                took = np.array([got[u][name]["page"] for u in keys])
                own = there & (took == home)
                enwik = np.array([source[pages[u][got[u][name]["page"]]] == "enwik9" for u in keys])
                silent = np.array([got[u][name]["none"] > math.log(0.5) for u in keys])
                r = right[part, reader, name]
                print("      %s, %s pages: the page of the question is among them for %.1f %% of the questions; the "
                      "answer is taken from it at %.1f %% of these (right at %.1f %% of them), from another page at "
                      "%.1f %% (right at %.1f %%); where it is not among them the reader is right at %.1f %%; a "
                      "paragraph of enwik9 gives the answer for %.1f %% of the questions (right at %.1f %% of "
                      "these); \"no answer\" gets more than a half at %.1f %%" % (
                          what, name, pct(there), pct(own[there]), pct(r[own]), pct(~own[there]),
                          pct(r[there & ~own]), pct(r[~there]), pct(enwik), pct(r[enwik]), pct(silent)))
    print()
    # what is compared is chosen on the dev half: more right answers, then F1, then fewer pages, then the first
    order = lambda reader, name: (em["dev", reader, name], f1["dev", reader, name], -int(name))
    base = max(MANY, key=lambda name: order(START, name))
    tuned = max(((reader, name) for reader, _ in TUNED for name in MANY), key=lambda c: order(*c))
    what = dict(READERS)
    print("  chosen on the dev half: the reader %s, asked with %s pages (%.1f %% of its questions), against the "
          "reader as it is, asked with %s pages (%.1f %%)" % (what[tuned[0]], tuned[1], em["dev", tuned[0], tuned[1]],
                                                              base, em["dev", START, base]))
    if args.trial:
        print("  a trial: the test half is not read, no rule is decided")
        return
    a, b = em["test", tuned[0], tuned[1]], em["test", START, base]
    d = a - b
    print("  T: a school on the pages of the larger library %s (the reader %s, asked with %s pages: %.1f %% of the "
          "questions of the test half; as it is, with %s pages: %.1f %%; %+.1f points; %.1f and more lifts, %.1f and "
          "less does not); %s" % (
              "lifts the answer" if d >= LIFTS else ("does not lift the answer" if d <= NOTHING else
                                                     "lifts the answer a little"), what[tuned[0]], tuned[1], a, base,
              b, d, LIFTS, NOTHING,
              split(right["test", tuned[0], tuned[1]], right["test", START, base], "taught further", "as it is")))
    a, b = em["test", tuned[0], "own"], em["test", START, "own"]
    d = a - b
    print("  S: the reader taught further %s (from the page of the question alone: %.1f %% against %.1f %% as it "
          "is, %+.1f points; a loss of %.1f and more is paid); %s" % (
              "pays with its reading of a page" if d <= -KEPT else "keeps its reading of a page", a, b, d, KEPT,
              split(right["test", tuned[0], "own"], right["test", START, "own"], "taught further", "as it is")))
    best = max(((em["test", reader, name], reader, name) for reader, _ in READERS for name in ("1",) + MANY))
    print("  for reading: the most the test half gets here is %.1f %% (the reader %s, %s page%s); the device of one "
          "page gave 32.3 %% on the larger library (stage 185), the reader as it is 39.0 %% with 3 pages (stage "
          "196) and 39.8 %% with the place of a page weighed in (stage 197); among the paragraphs of SQuAD alone it "
          "gave 46.5 %% with 3 pages of the new search (stage 194)" % (
              best[0], what[best[1]], best[2], "" if best[2] == "1" else "s"))


if __name__ == "__main__":
    main()
