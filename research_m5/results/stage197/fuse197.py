"""Stage 197, the place of a page in the search against the word of the reader.  The reader of stage 182 chooses the
page its answer comes from by its own marks alone; a law with a few numbers adds what the search says of the page (its
place among the pages found, its sum) to the mark of the reader, and the page with the highest sum gives the answer.
The cell and the reader read nothing here: stage 196 has read every page found by itself (a row for a question and a
page: the answer of the page, its log-probability, the log-probability of "no answer").  A law may also add how sure
the reader is of the best run of a page when it reads the page by itself (the reader that reads the pages together
does not have that number).

    python fuse197.py fit --each each.words.jsonl each.seek.jsonl --found found.words.jsonl found.seek.jsonl \
        --joint pair.words.jsonl pair.seek.jsonl --gold gold.json --out law.json
    python fuse197.py test --each ... --found ... --joint ... --gold gold.json --law law.json

fit reads the dev half only: every law is taught on four fifths of it and asked on the fifth left, five times; the
law, the search and the number of pages that answer most often are kept in law.json with the numbers taught on the
whole dev half.  test reads the test half once, with the law kept.

The mark of a page: the log-probability of its best run minus the log-probability of "no answer", both from the page
read by itself; that difference is what the reader compares between the pages when it reads them together (its
"no answer" is one number), so the law with no numbers has to choose the pages the reader chose in stage 196.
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

FOLDS, STEPS, RATE = 5, 400, 0.5
LIFTS, NOTHING = 2.0, 0.5
# a law: the names of what it adds to the mark of the reader, one number each
LAWS = {
    "reader": (),
    "place": ("place",),
    "sum": ("sum",),
    "place+sum": ("place", "sum"),
    "places": ("is2", "is3", "is4", "is5"),
    "places+sum": ("is2", "is3", "is4", "is5", "sum"),
    "sure": ("sure",),
    "place+sure": ("place", "sure"),
    "place+sum+sure": ("place", "sum", "sure"),
}


def pct(v):
    return 100.0 * float(np.mean(v)) if len(v) else float("nan")


def chance(a, b):
    n, k = a + b, min(a, b)
    if n == 0:
        return 1.0
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n)


class Pages:
    """The pages found for the questions of one half by one search, each read by itself."""

    def __init__(self, each, found, joint, gold, part):
        with open(found) as fh:
            rows = [r for r in map(json.loads, fh) if r["part"] == part]
        with open(each) as fh:
            said = [r for r in map(json.loads, fh) if r["part"] == part]
        many = len(rows[0]["found"])
        assert rows and len(said) == many * len(rows), "a row for every question and page"
        with open(joint) as fh:
            both = {r["uuid"]: r for r in map(json.loads, fh) if r["part"] == part}
        self.uuid = [r["uuid"] for r in rows]
        self.many, n = many, len(rows)
        self.mark, self.right, self.sure = np.zeros((n, many)), np.zeros((n, many)), np.zeros((n, many))
        self.reach = np.zeros((n, many), dtype=bool)
        self.score = np.array([r["score"][:many] for r in rows], dtype=np.float64)
        self.home = np.array([r["found"].index(r["home"]) if r["home"] in r["found"] else -1 for r in rows])
        self.answer = []
        for q, r in enumerate(rows):
            line = []
            for i in range(many):
                s = said[q * many + i]
                assert s["uuid"] == r["uuid"], "the rows of the pages are not in the order of the questions"
                self.mark[q, i] = s["1"]["logp"] - s["1"]["none"]
                self.sure[q, i] = s["1"]["logp"]
                self.right[q, i] = scores_of(s["1"]["answer"], gold[str(r["uuid"])])[0]
                self.reach[q, i] = s["reach"][0]
                line.append(s["1"]["answer"])
            self.answer.append(line)
        # what the reader said when it read the pages together (stage 196)
        self.joint = {k: np.array([both[u][k]["page"] for u in self.uuid]) for k in ("3", "5")
                      if k in both[self.uuid[0]]}
        self.joint_right = {k: np.array([scores_of(both[u][k]["answer"], gold[str(u)])[0] for u in self.uuid],
                                        dtype=np.float64) for k in self.joint}
        self.own_right = np.array([scores_of(both[u]["own"]["answer"], gold[str(u)])[0] for u in self.uuid],
                                  dtype=np.float64)

    def feats(self, names, k):
        """[questions, k, len(names)]: what a law adds to the marks of the first k pages."""
        place = np.arange(k, dtype=np.float64)
        out = []
        for name in names:
            if name == "place":
                f = np.broadcast_to(-np.log1p(place), (len(self.uuid), k))
            elif name == "sum":  # the sum of the search, as a share of the sum of the first page
                f = self.score[:, :k] / np.maximum(self.score[:, :1], 1e-9) - 1.0
            elif name == "sure":  # how sure the reader is of the best run of the page, the page read by itself
                f = self.sure[:, :k]
            else:
                f = np.broadcast_to((place == int(name[2:]) - 1).astype(np.float64), (len(self.uuid), k))
            out.append(f)
        return np.stack(out, -1) if out else np.zeros((len(self.uuid), k, 0))

    def choose(self, names, k, w):
        return (self.mark[:, :k] + self.feats(names, k) @ w).argmax(1)


def teach(pages, names, k, rows):
    """The numbers of a law: the pages with a right answer are to have the weight, among the first k pages, for the
    questions rows that have such a page.  The scale of the marks is taught too and divided out at the end."""
    w = np.zeros(len(names))
    if not names:
        return w
    right = pages.right[rows, :k] > 0
    keep = right.any(1)
    mark, right, f = pages.mark[rows, :k][keep], right[keep], pages.feats(names, k)[rows][keep]
    scale = 0.0  # the logarithm of the scale of the marks
    for _ in range(STEPS):
        z = math.exp(scale) * (mark + f @ w)
        z = z - z.max(1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(1, keepdims=True)
        r = p * right
        r /= r.sum(1, keepdims=True)
        d = r - p  # the slope of the log-likelihood by z
        w = w + RATE * math.exp(scale) * np.einsum("qk,qkf->f", d, f) / len(mark)
        scale += RATE * 0.1 * float((d * (mark + f @ w)).sum()) / len(mark)
        scale = min(max(scale, -4.0), 2.0)
    return w


def asked(pages, names, k, w, rows=None):
    took = pages.choose(names, k, w)
    right = pages.right[np.arange(len(took)), took]
    return right if rows is None else right[rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("fit", "test"))
    ap.add_argument("--each", nargs=2, required=True, help="each.words.jsonl each.seek.jsonl: the answers")
    ap.add_argument("--found", nargs=2, required=True, help="found.words.jsonl found.seek.jsonl of wide196.py")
    ap.add_argument("--joint", nargs=2, required=True, help="pair.words.jsonl pair.seek.jsonl: the pages together")
    ap.add_argument("--gold", required=True)
    ap.add_argument("--law", help="test: the law kept by fit")
    ap.add_argument("--out", help="fit: where the law is kept")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    with open(args.gold) as fh:
        gold = json.load(fh)
    part = "dev" if args.mode == "fit" else "test"
    searches = {name: Pages(e, f, j, gold, part)
                for name, e, f, j in zip(("words", "seek"), args.each, args.found, args.joint)}
    n = len(searches["words"].uuid)
    print("Stage 197 (%s): the %s half, %d questions; every page found by a search is read by itself, %d pages a "
          "question" % (args.mode, part, n, searches["words"].many))
    for name, p in searches.items():
        print("  %s:" % name)
        for k in sorted(p.joint, key=int):
            kk = int(k)
            took = p.choose((), kk, np.zeros(0))
            there = (p.home >= 0) & (p.home < kk)
            best = np.where(there, p.right[np.arange(n), np.maximum(p.home, 0)], p.joint_right[k])
            print("    %s pages: the pages read together answer %.1f %% of the questions; the law with no numbers "
                  "chooses the same page for %.1f %% and answers %.1f %%; the page of the question is among them for "
                  "%.1f %%; if the answer always came from it when it is there: %.1f %%; a page with a right answer "
                  "is among them for %.1f %%" % (
                      k, pct(p.joint_right[k]), pct(took == p.joint[k]), pct(asked(p, (), kk, np.zeros(0))),
                      pct(there), pct(best), pct(p.right[:, :kk].max(1))))
    if args.mode == "fit":
        rng = np.random.default_rng(args.seed)
        fold = rng.permutation(n) % FOLDS
        table = []
        print("  the laws, each taught on four fifths of the half and asked on the fifth left (the exact match, %):")
        for name, p in searches.items():
            for k in sorted({3, p.many}):
                for law, names in LAWS.items():
                    if any(x.startswith("is") and int(x[2:]) > k for x in names):
                        names = tuple(x for x in names if not (x.startswith("is") and int(x[2:]) > k))
                    right = np.zeros(n)
                    for f in range(FOLDS):
                        w = teach(p, names, k, np.flatnonzero(fold != f))
                        rows = np.flatnonzero(fold == f)
                        right[rows] = asked(p, names, k, w, rows)
                    w = teach(p, names, k, np.arange(n))
                    table.append(dict(search=name, pages=k, law=law, names=list(names), em=pct(right),
                                      w=[float(x) for x in w], whole=pct(asked(p, names, k, w))))
                    print("    %-5s %d pages, %-10s: %.1f (taught on the whole half and asked on it: %.1f; the "
                          "numbers: %s)" % (name, k, law, table[-1]["em"], table[-1]["whole"],
                                            ", ".join("%s %+.2f" % (a, b) for a, b in zip(names, w)) or "none"))
        best = max(table, key=lambda r: r["em"])
        plain = max((r for r in table if r["law"] == "reader"), key=lambda r: r["em"])
        print("  kept: %s, %d pages, the law %s -- %.1f %% of the questions of the dev half when it is asked on the "
              "fifth it was not taught on; the reader by its marks alone at its best: %.1f %% (%s, %d pages)" % (
                  best["search"], best["pages"], best["law"], best["em"], plain["em"], plain["search"],
                  plain["pages"]))
        if args.out:
            with open(args.out, "w") as fh:
                json.dump(dict(kept=best, plain=plain, table=table), fh, indent=1)
        return
    with open(args.law) as fh:
        law = json.load(fh)
    kept, plain = law["kept"], law["plain"]
    out = {}
    for name, r in (("kept", kept), ("plain", plain)):
        p = searches[r["search"]]
        out[name] = asked(p, tuple(r["names"]), r["pages"], np.array(r["w"]))
    a, b = out["kept"], out["plain"]
    only_a, only_b = int((a * (1 - b)).sum()), int(((1 - a) * b).sum())
    d = pct(a) - pct(b)
    print("  F: the place of a page in the search %s (the law kept -- %s, %d pages, %s: %.1f %% of the questions of "
          "the test half; the reader by its marks alone -- %s, %d pages: %.1f %%; %+.1f points; %.1f and more lifts, "
          "%.1f and less does not); both right %d, only the law %d, only the reader %d (such a split by chance: "
          "%.3f)" % ("lifts the answer" if d >= LIFTS else ("does not lift the answer" if d <= NOTHING else
                                                           "lifts the answer a little"),
                    kept["search"], kept["pages"], kept["law"], pct(a), plain["search"], plain["pages"], pct(b), d,
                    LIFTS, NOTHING, int((a * b).sum()), only_a, only_b, chance(only_a, only_b)))
    print("  the numbers of the law: %s" % (", ".join("%s %+.2f" % x for x in zip(kept["names"], kept["w"])) or
                                            "none"))


if __name__ == "__main__":
    main()
