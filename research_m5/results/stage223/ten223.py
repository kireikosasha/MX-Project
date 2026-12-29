"""Stage 223: ten kinds of questions, and the route sees the page.

Stage 217 asked whether its route -- the counts of the hashed runs of tokens of 256 questions of a kind, nothing
taught -- tells ten kinds of questions apart: SQuAD, the five sets of stage 188 and four more sets of MRQA (NewsQA,
DuoRC, RACE, TextbookQA).  It did not: 67.0 % of the questions went to their own kind.  Stage 222 gave a file a second
signature, the same counts over the pages that stand over those questions, and five kinds were told apart (97.4 %).
Here the ten kinds of stage 217 are routed again, the same pools and the same questions asked, with the second
signature and the weight of the page stage 222 chose.  No reader stands behind most of the kinds and no answer is
read: only where a question goes.

    python ten223.py describe --questions Q217.npz --squad DIR --mrqa DIR --out pages.npz [--plain]
    python ten223.py decide   --questions Q217.npz --pages pages.npz --pages-plain plain.npz --law law.json
                              --law-plain law-plain.json --part dev|test

describe  the pages of the questions the stage needs (the signatures and the questions asked, of both parts), as
          the files of SQuAD and MRQA hold them, in tokens of route218.tokens; --plain: the marks of the sets
          ([PAR], [TLE], [SEP], <P>, ...) are taken away first
decide    dev: the questions stage 217 used for its design (no test part); test: the test parts of the six sets
          with texts on the device and the last 300 questions of the four other sets -- the rule N of README
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.environ.get("MX_RESULTS") or os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(R, "stage222"))
import page222 as P  # noqa: E402  (it puts stages 218, 217 and 145 on the path)
from text145 import line  # noqa: E402

V = P.V
W = V.W
TEN, HOLD, FIVE, NAME = W.TEN, W.HOLD, W.FIVE, W.NAME
SIGN, SMALL = W.SIGN, W.SMALL
HOLDS, FAILS = W.TEN_HOLDS, W.TEN_FAILS  # N: 90 and 75, as in stage 217
WAS = 67.0                               # stage 217: the middle of the ten kinds with the question only
TEXT, MARKS = P.TEXT, P.MARKS
WEIGHTS = P.WEIGHTS


def plan(kind, role):
    """The pools of the signatures and the questions asked, as route217.main has them for its ten kinds."""
    def at(k, *roles):
        return np.flatnonzero((kind == k) & np.isin(role, roles))

    pools, asked = {}, {"dev": {}, "test": {}}
    for k in TEN:
        if k in HOLD:
            pools[k] = at(k, "school")
            asked["dev"][k] = pools[k][SIGN:SIGN + 1000]
            asked["test"][k] = at(k, "test")
        else:
            pools[k] = at(k, "dev", "spare")
            asked["dev"][k] = pools[k][SMALL:SMALL + 1000]
            asked["test"][k] = at(k, "test" if k in FIVE else "last")
    return pools, asked


def describe(args):
    z = np.load(args.questions)
    kind, role, uuid = z["kind"], z["role"], z["uuid"]
    pools, asked = plan(kind, role)
    need = np.unique(np.concatenate([pools[k][:SMALL] for k in TEN] + [asked[p][k] for p in asked for k in TEN]))
    text = {}

    def ids(k, *roles):
        return [str(uuid[i]) for i in need if kind[i] == k and role[i] in roles]

    for name, roles in (("train-v1.1.json", ("school",)), ("dev-v1.1.json", ("dev", "test"))):
        pages = P.squad_pages(os.path.join(args.squad, name))
        text.update((u, pages[u]) for u in ids("home", *roles))
    for k in ("nq", "hotpot"):
        text.update(P.mrqa_pages(os.path.join(args.mrqa, "train", V.FILES[k] + ".jsonl.gz"), ids(k, "school")))
    for k in TEN:
        if k != "home":
            text.update(P.mrqa_pages(os.path.join(args.mrqa, NAME[k] + ".jsonl.gz"),
                                     ids(k, "dev", "test", "spare", "last")))
    assert len(text) == len(need), (len(text), len(need))
    number, pages, page = {}, [], np.full(len(uuid), -1, dtype=np.int64)
    marked = {}
    for i in need:
        raw = text[str(uuid[i])]
        if P.MARK.search(raw):
            marked[str(kind[i])] = marked.get(str(kind[i]), 0) + 1
        t = line(P.MARK.sub(" ", raw) if args.plain else raw)
        if t not in number:
            number[t] = len(pages)
            pages.append(t)
        page[i] = number[t]
    tok, rank, looks, tok_at = V.tokens(pages, args.counts)
    np.savez_compressed(args.out, uuid=uuid, page=page, tok=tok, rank=rank, look=looks, tok_at=tok_at)
    print("TEN223 describe%s: %d questions of %d stand under %d different pages, %d tokens (%.0f a page); kept in %s"
          % (" (the marks of the sets are taken away)" if args.plain else "", len(need), len(uuid), len(pages),
             len(tok), len(tok) / len(pages), args.out))
    print("  the questions whose page carries a mark of its set: %s" % ", ".join(
        "%s %d of %d" % (NAME[k], marked.get(k, 0), int((kind[need] == k).sum())) for k in TEN))
    size = np.diff(tok_at)
    for k in TEN:
        ix = need[kind[need] == k]
        print("  %-22s %5d questions under %5d pages of %4.0f tokens in the middle" % (
            NAME[k] + ":", len(ix), len(np.unique(page[ix])), float(np.mean(size[np.unique(page[ix])]))))


class Ten(P.Route):
    """The two signatures of every one of the ten kinds, from the first SMALL questions of its pool."""

    def __init__(self, questions, pages, part):
        z, zp = np.load(questions), np.load(pages)
        self.kind, self.role, self.uuid, self.page = z["kind"], z["role"], z["uuid"], zp["page"]
        assert np.array_equal(zp["uuid"], self.uuid)
        self.gq, self.gp = W.Grams(z), W.Grams(zp)
        with open(os.path.join(R, "stage217/law.json")) as fh:
            chosen = json.load(fh)
        assert chosen["desc"] == "tokens" and chosen["small"] == SMALL, chosen
        self.law = chosen["law"]
        _, top, order, alpha = self.law.split(":")
        self.top, self.order, self.alpha = int(top), int(order), float(alpha)
        self.pools, asked = plan(self.kind, self.role)
        self.asked = asked[part]
        # a page that stands under a question asked in either part is not counted in a signature
        under = set(np.concatenate([self.page[asked[p][k]] for p in asked for k in TEN]).tolist())
        self.sign_q = [self.pools[k][:SMALL] for k in TEN]
        self.sign_p, self.left = [], {}
        for k in TEN:
            own = np.unique(self.page[self.pools[k][:SMALL]])
            assert own.min() >= 0, k
            keep = np.array([p for p in own.tolist() if p not in under], dtype=np.int64)
            self.sign_p.append(keep)
            self.left[k] = (len(keep), len(own) - len(keep))
        assert all(len(s) for s in self.sign_p), self.left
        self.logq = self.counts(self.gq, self.sign_q)
        self.logp = self.counts(self.gp, self.sign_p)

    def share(self, weight):
        """What part of the questions asked of every kind goes to its own kind, and where the others go."""
        conf = np.zeros((len(TEN), len(TEN)))
        for i, k in enumerate(TEN):
            pick = self.route(self.asked[k], weight)
            conf[i] = 100.0 * np.bincount(pick, minlength=len(TEN)) / max(1, len(pick))
        return conf


def decide(args):
    r, bare = Ten(args.questions, args.pages, args.part), Ten(args.questions, args.pages_plain, args.part)
    weight, weight_bare = P.weight_of(args.law), P.weight_of(args.law_plain)
    print("Stage 223: ten kinds, and the route sees the page -- the pools and the questions of stage 217 (a signature "
          "of %d questions of a kind, the law %s), a second signature from the pages over those questions, the "
          "weight of the page as stage 222 chose it (%s; %s for the pages without the marks of the sets)" % (
              SMALL, r.law, P.name_of(weight), P.name_of(weight_bare)))
    print("  the pages of a signature (a page that stands under a question asked in either part is left out): %s"
          % ", ".join("%s %d (left out %d)" % (NAME[k], r.left[k][0], r.left[k][1]) for k in TEN))
    print("  without the marks: %s" % ", ".join("%s %d" % (NAME[k], bare.left[k][0]) for k in TEN))
    was = W.Grams.route(r.gq, r.law, r.sign_q, np.concatenate([r.asked[k] for k in TEN]))
    old = np.concatenate([r.route(r.asked[k], 0.0) for k in TEN])
    assert np.array_equal(was, old), "the route of stage 217 is not repeated"
    conf0, conf1, conf2 = r.share(0.0), r.share(weight), bare.share(weight_bare)
    d0, d1, d2 = np.diag(conf0), np.diag(conf1), np.diag(conf2)
    print()
    print("  the %s, the share of the questions of a kind that goes to its own kind, %%: the question only (the "
          "route of stage 217), with the page, with the page without the marks of the sets" % (
              "questions of the design of stage 217 (in no test part)" if args.part == "dev"
              else "test parts and the last %d questions of the four sets no reader has read" % W.LAST))
    print("    %-22s %6s  %9s %9s %9s" % ("", "", "question", "page", "text"))
    for i, k in enumerate(TEN):
        print("    %-22s %6d  %9.1f %9.1f %9.1f" % (NAME[k] + ":", len(r.asked[k]), d0[i], d1[i], d2[i]))
    print("    %-22s %6s  %9.1f %9.1f %9.1f" % ("the middle of the ten:", "", d0.mean(), d1.mean(), d2.mean()))
    print()
    print("  where the questions of a kind (a row) go with the page, %:")
    print("    %-22s %s" % ("", " ".join("%8s" % k for k in TEN)))
    for i, k in enumerate(TEN):
        print("    %-22s %s" % (NAME[k] + ":", " ".join("%8.1f" % v for v in conf1[i])))
    print()
    if args.part == "dev":
        print("  for reading: the middle of the ten kinds by the weight of the page: %s; without the marks: %s" % (
            "; ".join("%s: %.1f" % (P.name_of(w), np.diag(r.share(w)).mean()) for w in WEIGHTS),
            "; ".join("%s: %.1f" % (P.name_of(w), np.diag(bare.share(w)).mean()) for w in WEIGHTS)))
        print("  the design questions: no rule is read")
        return
    mid = float(d1.mean())
    print("  N: %s (in the middle of the ten kinds %.1f %% of the questions go to their own kind with the page; with "
          "the question only %.1f %% -- stage 217 wrote %.1f; %.0f %% and more -- holds, %.0f %% and less -- does "
          "not hold; the worst kind with the page: %s %.1f %%)" % (
              "the route with the page holds ten kinds" if mid >= HOLDS
              else "the route with the page does not hold ten kinds" if mid <= FAILS
              else "the route with the page holds ten kinds in part", mid, float(d0.mean()), WAS, HOLDS, FAILS,
              NAME[TEN[int(d1.argmin())]], float(d1.min())))
    gain, kept = mid - float(d0.mean()), float(d2.mean()) - float(d0.mean())
    part = kept / gain if gain > 0 else float("nan")
    print("  M: %s (without the marks of the sets %.1f %% in the middle, %+.1f to the question only -- %.2f of the "
          "gain of the page as it is, %+.1f; %.2f and more -- the text, %.2f and less -- the marks)" % (
              "nothing to split: the page does not help" if gain < P.HELPS
              else "the text of the page carries its kind" if part >= TEXT
              else "the marks of the sets carry the kind of the page" if part <= MARKS
              else "the text and the marks carry the kind of the page together",
              float(d2.mean()), kept, part, gain, TEXT, MARKS))
    print()
    print("  for reading: where the questions of a kind (a row) go with the page without the marks, %:")
    print("    %-22s %s" % ("", " ".join("%8s" % k for k in TEN)))
    for i, k in enumerate(TEN):
        print("    %-22s %s" % (NAME[k] + ":", " ".join("%8.1f" % v for v in conf2[i])))
    print("  for reading: the middle of the ten kinds by the weight of the page: %s; without the marks: %s" % (
        "; ".join("%s: %.1f" % (P.name_of(w), np.diag(r.share(w)).mean()) for w in WEIGHTS),
        "; ".join("%s: %.1f" % (P.name_of(w), np.diag(bare.share(w)).mean()) for w in WEIGHTS)))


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
    c = sub.add_parser("decide")
    c.add_argument("--questions", required=True)
    c.add_argument("--pages", required=True)
    c.add_argument("--pages-plain", required=True)
    c.add_argument("--law", required=True)
    c.add_argument("--law-plain", required=True)
    c.add_argument("--part", required=True, choices=("dev", "test"))
    args = ap.parse_args()
    {"describe": describe, "decide": decide}[args.cmd](args)


if __name__ == "__main__":
    main()
