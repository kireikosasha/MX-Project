"""Stage 180: the decision.  The third reader has given an answer to every question on each of the three pages a
search found first; here one of the three is taken by a chooser, and the answers taken are scored by the rules of
SQuAD.  A chooser sees, of every page: how sure the reader is of its answer (the logarithm of the weight of the run
it gives), how sure the judge is that the page has no answer (only for the device with the pointers), how far the
score of the search is below the score of the first page, and which page it is.  Two kinds of choosers are fitted
on the dev half: a sum with weights from a short list, and a logistic regression that tells a right answer from a
wrong one.  The kind is taken by fitting on one half of the dev half and choosing on the other; the chooser of that
kind is then fitted on the whole dev half, and the rules of README are read on the test half.  For reading, the
regression also says where the device would keep silent (the answer is right with less than a half).

    python decide180.py --look PAGE1 PAGE2 PAGE3 [--blind PAGE1 PAGE2 PAGE3] --probes PROBES2 PROBES3
                        --reference gpt176.sole.jsonl --gold gold.json
"""
import argparse
import itertools
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage175"))
from span175 import scores_of  # noqa: E402

STEP = 2.0
JUDGE = (0.0, 1.0, 3.0)      # the weights of the judge
LATER = (0.0, 1.0, 2.0)      # what a page that is not the first loses at once
SEARCH = (0.0, 0.1, 0.3, 1.0)  # the weights of the gap of the search
LOW = -20.0


def chance(a, b):
    """How often a split at least as uneven as a against b comes by chance when both sides are equally likely."""
    n, k = a + b, min(a, b)
    if n == 0:
        return 1.0
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n)


def rows_of(path, gold):
    out = {}
    with open(path) as fh:
        for r in map(json.loads, fh):
            r["em"], r["f1"] = scores_of(r["answer"], gold[r["uuid"]])
            assert r["uuid"] not in out, path
            out[r["uuid"]] = r
    return out


class Pages:
    """What a chooser sees of the three pages of every question of a half, and how right each answer is."""

    def __init__(self, pages, gaps, part, pointers):
        self.us = sorted(u for u, r in pages[0].items() if r["part"] == part)
        for p in pages[1:]:
            assert sorted(u for u, r in p.items() if r["part"] == part) == self.us, "the pages have other questions"
        get = lambda key: np.array([[float(p[u][key]) for p in pages] for u in self.us])
        self.em, self.f1 = get("em"), get("f1")
        self.sure = np.maximum(np.nan_to_num(get("logp"), nan=LOW, neginf=LOW), LOW)
        self.judge = np.log(np.maximum(1.0 - np.nan_to_num(get("judge"), nan=0.0), 1e-6)) if pointers else None
        self.gap = np.array([[0.0, gaps[0][u], gaps[1][u]] for u in self.us])
        self.reach = np.array([[bool(p[u]["reach"]) for p in pages] for u in self.us])
        self.pointers = pointers

    def __len__(self):
        return len(self.us)

    def only(self, sel):
        new = Pages.__new__(Pages)
        new.us = [self.us[i] for i in sel]
        for k in ("em", "f1", "sure", "gap", "reach"):
            setattr(new, k, getattr(self, k)[sel])
        new.judge = self.judge[sel] if self.pointers else None
        new.pointers = self.pointers
        return new

    def features(self):
        later = np.zeros((len(self), 3, 2))
        later[:, 1, 0] = later[:, 2, 1] = 1.0
        cols = [np.ones((len(self), 3)), self.sure] + ([self.judge] if self.pointers else []) + [self.gap]
        return np.concatenate([np.stack(cols, -1), later], -1)

    def marks(self, pick):
        rows = np.arange(len(self))
        return 100.0 * self.em[rows, pick].mean(), 100.0 * self.f1[rows, pick].mean()


def sums_of(pointers):
    return [w for w in itertools.product(JUDGE if pointers else (0.0,), LATER, SEARCH)]


def by_sum(pages, w):
    a, c, d = w
    value = pages.sure + d * pages.gap
    if pages.pointers:
        value = value + a * pages.judge
    value[:, 1:] -= c
    return value.argmax(1)


def best_sum(pages):
    """The sum that takes the most right answers of these pages (then the highest F1, then the first of the list)."""
    return max(sums_of(pages.pointers), key=lambda w: pages.marks(by_sum(pages, w)))


def regression(pages, ridge=1e-2, steps=60):
    """A logistic regression: is the answer of a page right?"""
    x = pages.features().reshape(-1, pages.features().shape[-1])
    y = pages.em.reshape(-1)
    w = np.zeros(x.shape[1])
    pen = ridge * np.eye(x.shape[1])
    pen[0, 0] = 0.0
    for _ in range(steps):
        p = 1.0 / (1.0 + np.exp(-np.clip(x @ w, -30, 30)))
        grad = x.T @ (p - y) + pen @ w
        hess = (x * (p * (1 - p))[:, None]).T @ x + pen + 1e-8 * np.eye(x.shape[1])
        step = np.linalg.solve(hess, grad)
        w = w - step
        if np.abs(step).max() < 1e-9:
            break
    return w


def by_regression(pages, w):
    return (pages.features() @ w).argmax(1)


def crossed(pages, fit, choose):
    """Fitted on one half of these pages, chosen on the other, and the other way round."""
    halves = [np.arange(0, len(pages), 2), np.arange(1, len(pages), 2)]
    pick = np.zeros(len(pages), dtype=np.int64)
    for a, b in ((0, 1), (1, 0)):
        pick[halves[b]] = choose(pages.only(halves[b]), fit(pages.only(halves[a])))
    return pick


def names_of(pointers):
    return ["a constant", "the reader is sure"] + (["the judge finds an answer"] if pointers else []) + \
        ["the gap of the search", "the second page", "the third page"]


def decide(name, what, pages3, gaps, pointers, reference):
    dev, test = (Pages(pages3, gaps, part, pointers) for part in ("dev", "test"))
    first = np.zeros(len(dev), dtype=np.int64)
    print("%s (%s): %d questions of the dev half, %d of the test half" % (name, what, len(dev), len(test)))
    print("  the dev half: the first page only: the exact match %.1f %%, F1 %.1f %%; if the page with a right answer "
          "were always taken: %.1f %%" % (dev.marks(first) + (100.0 * dev.em.max(1).mean(),)))
    for r in (1, 2):
        print("      the page found %s: the answer is in reach at %.1f %% of the questions, the answer given there "
              "is right at %.1f %%" % (("second", "third")[r - 1], 100.0 * dev.reach[:, r].mean(),
                                       100.0 * dev.em[:, r].mean()))
    cs = dev.marks(crossed(dev, best_sum, by_sum))
    cr = dev.marks(crossed(dev, regression, by_regression))
    w_sum, w_reg = best_sum(dev), regression(dev)
    print("  the sum, fitted on one half of the dev half and choosing on the other: %.1f %% (F1 %.1f %%); fitted on "
          "all of it: the judge %.1f, a later page loses %.1f, the search %.1f -- %.1f %% there" % (
              cs + w_sum + (dev.marks(by_sum(dev, w_sum))[0],)))
    print("  the regression, the same way: %.1f %% (F1 %.1f %%); fitted on all of it: %s -- %.1f %% there" % (
        cr + ("; ".join("%s %+.2f" % (n, v) for n, v in zip(names_of(pointers), w_reg)),
              dev.marks(by_regression(dev, w_reg))[0])))
    kind = "the regression" if cr > cs else "the sum"
    pick = by_regression(test, w_reg) if cr > cs else by_sum(test, w_sum)
    print("  the chooser taken is %s" % kind)
    rows = np.arange(len(test))
    one = np.zeros(len(test), dtype=np.int64)
    m1, m3 = test.marks(one), test.marks(pick)
    e1, e3 = test.em[:, 0] > 0, test.em[rows, pick] > 0
    only3, only1 = int((e3 & ~e1).sum()), int((e1 & ~e3).sum())
    later = pick > 0
    print("  the test half:")
    print("      the first page only:   the exact match %5.1f %%, F1 %5.1f %%" % m1)
    print("      one of three pages:    the exact match %5.1f %%, F1 %5.1f %% (%+.1f points); both right %d, only "
          "with three pages %d, only with the first %d (such a split by chance: %.3f)" % (
              m3 + (m3[0] - m1[0], int((e1 & e3).sum()), only3, only1, chance(only3, only1))))
    print("      %d answers (%.1f %%) are taken from a later page: %d of them are right, and the answer of the first "
          "page was right for %d of them; the page taken is the second %d times, the third %d times" % (
              int(later.sum()), 100.0 * later.mean(), int(e3[later].sum()), int(e1[later].sum()),
              int((pick == 1).sum()), int((pick == 2).sum())))
    print("      if the page with a right answer were always taken: %.1f %%; a right answer stands on a later page "
          "and not on the first for %.1f %% of the questions" % (
              100.0 * test.em.max(1).mean(), 100.0 * ((test.em[:, 1:].max(1) > 0) & ~e1).mean()))
    other = by_sum(test, w_sum) if cr > cs else by_regression(test, w_reg)
    print("      for reading: %s gives %.1f %%; the page the reader is the most sure of %.1f %%%s" % (
        "the sum" if cr > cs else "the regression", test.marks(other)[0], test.marks(test.sure.argmax(1))[0],
        "; the page the judge finds an answer on the most %.1f %%" % test.marks(test.judge.argmax(1))[0]
        if pointers else ""))
    # silence, for reading: the regression says how likely the answer of a page is right
    likely = 1.0 / (1.0 + np.exp(-np.clip(test.features() @ w_reg, -30, 30)))
    for label, taken, right in (("the first page only", one, e1), ("one of three pages", pick, e3)):
        said = likely[rows, taken] >= 0.5
        print("      for reading, silence (%s): where the regression gives the answer less than a half the device "
              "keeps silent; it answers %d questions (%.1f %%), %.1f %% of them right; of all the questions it "
              "answers %.1f %% right" % (label, int(said.sum()), 100.0 * said.mean(),
                                         100.0 * right[said].mean() if said.any() else float("nan"),
                                         100.0 * (right & said).mean()))
    ref = np.array([reference[u]["em"] for u in test.us]) > 0
    o3, orf = int((e3 & ~ref).sum()), int((ref & ~e3).sum())
    print("      the reference that writes by itself, on the first page only: %.1f %%; both right %d, only the device "
          "%d, only the reference %d (such a split by chance: %.3f)" % (
              100.0 * ref.mean(), int((e3 & ref).sum()), o3, orf, chance(o3, orf)))
    return m3[0] - m1[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--look", nargs=3, required=True, help="the answers of the reader on the pages found 1, 2, 3")
    ap.add_argument("--blind", nargs=3, help="the same of the reader that gets nothing of the two readings")
    ap.add_argument("--probes", nargs=2, required=True, help="the probes of the pages found 2 and 3")
    ap.add_argument("--reference", required=True)
    ap.add_argument("--gold", required=True)
    args = ap.parse_args()
    with open(args.gold) as fh:
        gold = json.load(fh)
    gaps = []
    for path in args.probes:
        with open(path) as fh:
            gaps.append({p["uuid"]: float(p["score"]) - float(p["first"]) for p in map(json.loads, fh)})
    reference = rows_of(args.reference, gold)
    print("Stage 180: the device reads the three pages a search found first and takes one of the three answers")
    print()
    d = decide("with the pointers", "the reader look of stage 175, the judge deed",
               [rows_of(p, gold) for p in args.look], gaps, True, reference)
    words = lambda d: "lifts the answer" if d >= STEP else "hurts the answer" if d <= -STEP else "changes little"
    lines = ["  X: with the pointers, reading three pages %s (%+.1f points of the exact match to the first page only; "
             "the threshold is %.1f)" % (words(d), d, STEP)]
    if args.blind:
        print()
        d = decide("without the pointers", "the reader blind of stage 177, no judge",
                   [rows_of(p, gold) for p in args.blind], gaps, False, reference)
        lines.append("  Y: without the pointers, reading three pages %s (%+.1f points; the threshold is %.1f)" % (
            words(d), d, STEP))
    else:
        lines.append("  Y: not decided -- the reader that gets nothing of the two readings has not read the test half")
    print()
    print("\n".join(lines))


if __name__ == "__main__":
    main()
