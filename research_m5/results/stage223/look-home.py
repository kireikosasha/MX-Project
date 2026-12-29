"""A look after stage 223 (it did not become a stage): the home is the file by default.

Stage 223: with a signature of 256 questions a kind and the pages over them the route sends 87.3 % of the questions
of ten kinds to their own kind, and the home is the kind it loses (44.6 %): questions about anything, under a
signature as small as the signatures of nine narrow kinds.  But on the device the home is not one kind of ten.  It is
the file every question goes to when no other file claims it, and its school has 15 328 questions, not 256.  Here the
ten kinds of stage 223 are routed again, the same pools and the same questions asked; only the home changes: its two
signatures are counted from more of its school questions (and the pages over them), and a margin may be added to
its score.  Nothing is taught and no answer is read.

    python look-home.py describe --questions Q217.npz --squad DIR --mrqa DIR --out pages.npz [--plain]
    python look-home.py design   --questions Q217.npz --pages pages.npz --law222 law.json --out law.json
    python look-home.py decide   --questions Q217.npz --pages pages.npz --pages-plain plain.npz --law222 law.json
                               --law222-plain law-plain.json --law law.json --law-plain law-plain.json

describe  ten223.describe with the pages of the first 3000 school questions of the home added
design    the design questions of stage 217 (in no test part): the share that goes to its own kind under every size
          of the signature of the home and every margin; the pair with the largest middle of the ten kinds is
          written to law.json (a tie: the smaller size, then the smaller margin)
decide    the test parts of the six sets with texts on the device and the last 300 questions of the four other sets:
          the rules of README
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.environ.get("MX_RESULTS") or os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(R, "stage223"))
import ten223 as T  # noqa: E402

P, W, TEN, NAME, SMALL = T.P, T.W, T.TEN, T.NAME, T.SMALL
SIZES = (256, 1000, 3000)
MARGINS = (0.0, 2.0, 4.0, 8.0, 12.0)
HOLDS, FAILS = T.HOLDS, T.FAILS  # N: 90 and 75, as in stages 217 and 223
WAS = 87.3                       # stage 223: the middle of the ten kinds
HOME_HOLDS, HOME_FAILS = 80.0, 60.0  # H: the share of the home questions that stays at home
PAYS = 2.0                       # S: what the nine other kinds may lose in the middle


def describe(args):
    plan = T.plan

    def wider(kind, role):  # the pages of the larger signatures of the home are described too
        pools, asked = plan(kind, role)
        asked = {p: dict(a) for p, a in asked.items()}
        asked["dev"]["home"] = np.concatenate([pools["home"][:max(SIZES)], asked["dev"]["home"]])
        return pools, asked

    T.plan = wider
    try:
        T.describe(args)
    finally:
        T.plan = plan


class Home(T.Ten):
    """The ten kinds of stage 223 with the signatures of the home counted from its first SIZE school questions."""

    def __init__(self, questions, pages, part, size=SMALL):
        super().__init__(questions, pages, part)
        self.size = size
        if size != SMALL:
            _, asked = T.plan(self.kind, self.role)
            under = set(np.concatenate([self.page[asked[p][k]] for p in asked for k in TEN]).tolist())
            self.sign_q[0] = self.pools["home"][:size]
            own = np.unique(self.page[self.sign_q[0]])
            assert own.min() >= 0, "the pages of the school of the home are not described"
            self.sign_p[0] = np.array([p for p in own.tolist() if p not in under], dtype=np.int64)
            self.left["home"] = (len(self.sign_p[0]), len(own) - len(self.sign_p[0]))
            self.logq = self.counts(self.gq, self.sign_q)
            self.logp = self.counts(self.gp, self.sign_p)

    def scores(self, ix, weight):
        sq, _ = self.sums(self.gq, self.logq, ix)
        if weight == 0.0:
            return sq
        sp, n = self.sums(self.gp, self.logp, self.page[ix])
        if weight == "all":
            return sq + sp
        return sq + float(weight) * sp / np.maximum(n, 1.0)[:, None]

    def conf(self, weight, margin=0.0):
        """Where the questions asked of every kind (a row) go, %; the margin is added to the score of the home."""
        out = np.zeros((len(TEN), len(TEN)))
        for i, k in enumerate(TEN):
            s = self.scores(self.asked[k], weight)
            s[:, 0] += margin
            out[i] = 100.0 * np.bincount(s.argmax(1), minlength=len(TEN)) / max(1, len(s))
        return out


def design(args):
    weight = P.weight_of(args.law222)
    print("Stage 224, the design: the home as the file by default -- the design questions of stage 217 (in no test "
          "part), the weight of the page %s (stage 222); the share that goes to its own kind, %%" % P.name_of(weight))
    print("    %-34s %s %7s %7s" % ("the home: questions (pages), margin", " ".join("%7s" % k[:7] for k in TEN),
                                    "middle", "nine"))
    table = []
    for size in SIZES:
        r = Home(args.questions, args.pages, "dev", size)
        for margin in MARGINS:
            d = np.diag(r.conf(weight, margin))
            table.append((size, margin, [float(v) for v in d], float(d.mean()), float(d[1:].mean())))
            print("    %-34s %s %7.1f %7.1f" % ("%d (%d), %g" % (size, r.left["home"][0], margin),
                                                " ".join("%7.1f" % v for v in d), d.mean(), d[1:].mean()))
    best = max(table, key=lambda row: (round(row[3], 9), -row[0], -row[1]))
    with open(args.out, "w") as fh:
        json.dump({"size": best[0], "margin": best[1], "weight": P.name_of(weight), "table": table}, fh)
    print("  chosen: the signature of the home from %d questions, the margin %g (the middle of the ten %.1f %%; as "
          "stage 223 routed them, 256 and 0: %.1f %%) -- written to %s" % (
              best[0], best[1], best[3], table[0][3], os.path.basename(args.out)))


def read_law(path):
    with open(path) as fh:
        law = json.load(fh)
    return int(law["size"]), float(law["margin"])


def decide(args):
    weight, weight_bare = P.weight_of(args.law222), P.weight_of(args.law222_plain)
    size, margin = read_law(args.law)
    size_bare, margin_bare = read_law(args.law_plain)
    old = Home(args.questions, args.pages, "test")
    new = Home(args.questions, args.pages, "test", size)
    bare = Home(args.questions, args.pages_plain, "test", size_bare)
    print("Stage 224: the home is the file by default -- the ten kinds of stage 223, the signatures of the home from "
          "its first %d school questions (%d pages) and %g added to its score; the others as they were (256 "
          "questions of a kind); the weight of the page %s; chosen on the design questions, no answer read" % (
              size, new.left["home"][0], margin, P.name_of(weight)))
    c0, c1, c2 = old.conf(weight), new.conf(weight, margin), bare.conf(weight_bare, margin_bare)
    q0 = old.conf(0.0)
    d0, d1, d2, dq = np.diag(c0), np.diag(c1), np.diag(c2), np.diag(q0)
    assert abs(float(d0.mean()) - WAS) < 0.06, "the route of stage 223 is not repeated: %.2f" % d0.mean()
    print()
    print("  the test parts and the last %d questions of the four sets no reader has read, the share of the "
          "questions of a kind that goes to its own kind, %%: the question only (stage 217), with the page (stage "
          "223), the home by default, the same without the marks of the sets (the home from %d questions, the "
          "margin %g, the weight %s)" % (W.LAST, size_bare, margin_bare, P.name_of(weight_bare)))
    print("    %-22s %6s  %9s %9s %9s %9s" % ("", "", "question", "page", "default", "text"))
    for i, k in enumerate(TEN):
        print("    %-22s %6d  %9.1f %9.1f %9.1f %9.1f" % (NAME[k] + ":", len(new.asked[k]), dq[i], d0[i], d1[i], d2[i]))
    print("    %-22s %6s  %9.1f %9.1f %9.1f %9.1f" % ("the middle of the ten:", "", dq.mean(), d0.mean(), d1.mean(),
                                                    d2.mean()))
    print("    %-22s %6s  %9.1f %9.1f %9.1f %9.1f" % ("the nine without home:", "", dq[1:].mean(), d0[1:].mean(),
                                                    d1[1:].mean(), d2[1:].mean()))
    print()
    print("  where the questions of a kind (a row) go with the home by default, %:")
    print("    %-22s %s" % ("", " ".join("%8s" % k for k in TEN)))
    for i, k in enumerate(TEN):
        print("    %-22s %s" % (NAME[k] + ":", " ".join("%8.1f" % v for v in c1[i])))
    print()
    mid = float(d1.mean())
    print("  N: %s (in the middle of the ten kinds %.1f %% of the questions go to their own kind; stage 223: %.1f; "
          "%.0f %% and more -- holds, %.0f %% and less -- does not hold; the worst kind: %s %.1f %%)" % (
              "the route with the home by default holds ten kinds" if mid >= HOLDS
              else "the route with the home by default does not hold ten kinds" if mid <= FAILS
              else "the route with the home by default holds ten kinds in part", mid, float(d0.mean()), HOLDS, FAILS,
              NAME[TEN[int(d1.argmin())]], float(d1.min())))
    print("  H: %s (%.1f %% of the home questions stay at home; stage 223: %.1f; %.0f %% and more -- finds, %.0f %% "
          "and less -- does not)" % (
              "the home finds its questions" if d1[0] >= HOME_HOLDS
              else "the home does not find its questions" if d1[0] <= HOME_FAILS
              else "the home finds its questions in part", d1[0], d0[0], HOME_HOLDS, HOME_FAILS))
    nine = float(d1[1:].mean() - d0[1:].mean())
    took = float(np.mean([c1[i][0] for i in range(1, len(TEN))]))
    print("  S: %s (the nine other kinds: %.1f %% in the middle against %.1f %% in stage 223, %+.1f; the threshold "
          "is -%.1f; the home takes %.1f %% of their questions in the middle, in stage 223 it took %.1f %%; the most "
          "from %s: %.1f %%)" % (
              "the home by default does not take the questions of the others" if nine > -PAYS
              else "the home by default takes the questions of the others", float(d1[1:].mean()),
              float(d0[1:].mean()), nine, PAYS, took, float(np.mean([c0[i][0] for i in range(1, len(TEN))])),
              NAME[TEN[1 + int(np.argmax([c1[i][0] for i in range(1, len(TEN))]))]],
              float(max(c1[i][0] for i in range(1, len(TEN))))))
    print()
    print("  for reading: without the marks of the sets: %.1f %% in the middle of the ten, the home %.1f %%, the "
          "nine %.1f %%" % (float(d2.mean()), d2[0], float(d2[1:].mean())))
    for label, r, w in (("the page as it is", None, weight), ("without the marks", "plain", weight_bare)):
        rows = []
        for s in SIZES:
            h = Home(args.questions, args.pages if r is None else args.pages_plain, "test", s)
            rows.append("%d: %s" % (s, ", ".join("%g: %.1f" % (m, float(np.diag(h.conf(w, m)).mean()))
                                                 for m in MARGINS)))
        print("  for reading: the middle of the ten by the size of the signature of the home and the margin, %s: %s"
              % (label, "; ".join(rows)))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("describe")
    d.add_argument("--questions", required=True, help="questions.npz of stage 217")
    d.add_argument("--squad", required=True)
    d.add_argument("--mrqa", required=True, help="the folder with the development sets of MRQA; train/ in it")
    d.add_argument("--counts", default=os.path.join(R, "stage146/data/word-counts.npz"))
    d.add_argument("--out", required=True)
    d.add_argument("--plain", action="store_true")
    g = sub.add_parser("design")
    g.add_argument("--questions", required=True)
    g.add_argument("--pages", required=True)
    g.add_argument("--law222", required=True)
    g.add_argument("--out", required=True)
    c = sub.add_parser("decide")
    c.add_argument("--questions", required=True)
    c.add_argument("--pages", required=True)
    c.add_argument("--pages-plain", required=True)
    c.add_argument("--law222", required=True)
    c.add_argument("--law222-plain", required=True)
    c.add_argument("--law", required=True)
    c.add_argument("--law-plain", required=True)
    args = ap.parse_args()
    {"describe": describe, "design": design, "decide": decide}[args.cmd](args)


if __name__ == "__main__":
    main()
