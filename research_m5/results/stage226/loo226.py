"""Stage 226: do the kinds a reader knows make the next kind cheaper?

Stage 224: words (the reader of the device with no net; it has been to one school, the questions of SQuAD) taught
further on the first 256 answers of a set gets about a half of what the whole school of the set gives.  Here the
reader that takes the 256 examples has been to more schools.  For every set X of the four with a school, base-X is
words taught further on the whole schools of the three OTHER sets mixed with a rehearsal of the home; it has seen no
question of X.  X-few is base-X taught further on the first 256 answers of X, as words was in stage 224.

    python loo226.py decide --questions Q.npz --pages pages.npz --law law.json --part dev|test --answers DIR
                            --none-all DIR --none-few DIR --gold-news gold-3.json [--trial]

--answers   the answers of the readers of this stage: base-nq, base-hotpot, base-news, base-re (three schools and
            the home, no question of the set named) and nq-few, hotpot-few, news-few, re-few (base-X and the first
            256 answers of X)
--none-all  the answers of the five files of stage 218 (words; words and the whole school of a set)
--none-few  the answers of the five files of stage 224 (words; words and the first 256 answers of a set)
--trial     only the questions every reader of this stage has answered (a check of the glue, no rule)
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.environ.get("MX_RESULTS") or os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(R, "stage224"))
import few224 as F  # noqa: E402  (it puts stage 222 on the path, and that one stages 218, 217, 188)

P = F.P
V = P.V
pct, rows, scores_of = P.pct, P.rows, P.scores_of
KINDS, SETS, READER, NAME = P.KINDS, P.SETS, P.READER, P.NAME
OWN, NONE, SIX = P.OWN, P.NONE, P.SIX
FEW = F.FEW                       # 256
TEACH, NOT_TEACH = 3.0, 1.0       # Z: points a set gets from the schools of the other three, with no example of it
CHEAPER, NOT_CHEAPER = 3.0, 1.0   # M: points the 256 examples of a set give more when the reader knows three kinds
HOLDS = 2.0                       # the home of a reader of four schools, for reading
TEXTS = ("alone", "o1", "o2", "o3")


def said_of(folder, names):
    said = {w: {} for w in names}
    for w in names:
        for t in TEXTS:
            for a in rows(os.path.join(folder, "%s.%s.jsonl" % (w, t))):
                said[w][a["uuid"]] = a["answer"]
    return said


def decide(args):
    few = F.Few(args.questions, args.pages, FEW)
    weight, part = P.weight_of(args.law), args.part
    print("Stage 226: do the kinds a reader knows make the next kind cheaper -- for every set X of the four with a "
          "school, base-X is words taught further on the whole schools of the three other sets and a rehearsal of "
          "the home (no question of X), and X-few is base-X taught further on the first %d answers of X; next to "
          "them words, words and %d answers of X (stage 224), words and the whole school of X (stage 218)" % (
              FEW, FEW))
    none = [READER[k] for k in KINDS]
    base = ["base-%s" % k for k in OWN]
    bfew = ["%s-few" % k for k in OWN]
    said = dict(nall=said_of(args.none_all, none), nfew=said_of(args.none_few, none),
                base=said_of(args.answers, base), bfew=said_of(args.answers, bfew))
    names = dict(nall=none, nfew=none, base=base, bfew=bfew)
    idx = {c: few.at(c, part) for c in SETS}
    if args.trial:  # only the questions every reader of this stage has answered
        have = set.intersection(*(set(said[f][w]) for f in ("base", "bfew") for w in names[f]))
        idx = {c: np.array([i for i in idx[c] if str(few.uuid[i]) in have], dtype=np.int64) for c in SETS}
        print("  a trial: %s questions are answered by every reader" % ", ".join(
            "%s %d" % (c, len(idx[c])) for c in SETS))
    with open(os.path.join(R, "stage175/data/gold.json")) as fh:
        gold = json.load(fh)
    with open(os.path.join(R, "stage188/data/gold.json")) as fh:
        gold.update(json.load(fh))
    with open(args.gold_news) as fh:
        gold.update(json.load(fh))

    def score(answers, c):
        return np.array([scores_of(answers[str(u)], gold[str(u)]) for u in few.uuid[idx[c]]]).reshape(-1, 2)

    marks = {f: {c: np.stack([score(said[f][w], c) for w in names[f]]) for c in SETS} for f in said}
    same = sum(said["nall"]["words"][u] == said["nfew"]["words"][u] for u in said["nfew"]["words"])
    print("  words answers in stage 224 as in stage 218 at %d of %d questions" % (same, len(said["nfew"]["words"])))
    assert same >= 0.995 * len(said["nfew"]["words"]), "words does not answer as in stage 218"

    def of(f, w, c, col=0):  # the marks of a reader of a family on a set
        return marks[f][c][names[f].index(w)][:, col]

    em = {}
    for x in OWN:  # the set a reader has not seen, then has seen 256 answers of
        em[x] = dict(words=pct(of("nall", "words", x)), few=pct(of("nfew", x, x)), whole=pct(of("nall", x, x)),
                     base=pct(of("base", "base-%s" % x, x)), bfew=pct(of("bfew", "%s-few" % x, x)),
                     f1_few=pct(of("nfew", x, x, 1)), f1_bfew=pct(of("bfew", "%s-few" % x, x, 1)),
                     home_base=pct(of("base", "base-%s" % x, "home")),
                     home_bfew=pct(of("bfew", "%s-few" % x, "home")), home_few=pct(of("nfew", x, "home")),
                     # the three sets base-X has been to school on: base-X against the file of each
                     taught=float(np.mean([pct(of("base", "base-%s" % x, y)) for y in OWN if y != x])),
                     files=float(np.mean([pct(of("nall", y, y)) for y in OWN if y != x])),
                     none_base=float(np.mean([pct(of("base", "base-%s" % x, c)) for c in NONE])),
                     none_bfew=float(np.mean([pct(of("bfew", "%s-few" % x, c)) for c in NONE])))
    mid = lambda who: float(np.mean([em[x][who] for x in OWN]))  # noqa: E731
    cols = ("words", "few", "whole", "base", "bfew")
    home = pct(of("nall", "words", "home"))
    none_words = float(np.mean([pct(of("nall", "words", c)) for c in NONE]))
    print()
    print("  the %s parts, the exact match on the set X.  words alone; words and %d answers of X (stage 224); words "
          "and the whole school of X (stage 218); base-X (three other schools and the home, no question of X); "
          "base-X and %d answers of X" % (part, FEW, FEW))
    print("    %-22s %5s  %s" % ("", "", "  ".join("%10s" % w for w in (
        "words", "words+256", "whole", "base", "base+256"))))
    for x in OWN:
        print("    %-22s %5d  %s" % (NAME[x] + ":", len(idx[x]), "  ".join("%10.1f" % em[x][w] for w in cols)))
    print("    %-22s %5s  %s" % ("the middle of the four:", "", "  ".join("%10.1f" % mid(w) for w in cols)))
    print()
    print("  the home (%d questions; words alone %.1f %%) and what else a reader holds" % (len(idx["home"]), home))
    print("    %-22s  %s" % ("the set X", "  ".join("%12s" % w for w in (
        "base at home", "+256 at home", "words+256", "base: its 3", "their files", "base: none", "+256: none"))))
    for x in OWN:
        print("    %-22s  %s" % (NAME[x] + ":", "  ".join("%12.1f" % em[x][w] for w in (
            "home_base", "home_bfew", "home_few", "taught", "files", "none_base", "none_bfew"))))
    print("    %-22s  %s" % ("the middle of the four:", "  ".join("%12.1f" % mid(w) for w in (
        "home_base", "home_bfew", "home_few", "taught", "files", "none_base", "none_bfew"))))
    print("    (its 3 -- the three sets base-X has been to school on, the middle, against the files of those sets "
          "taught from words on one school each; none -- DROP and BioASQ, the middle; words alone there %.1f %%)" % (
              none_words))
    print()
    if part == "dev" or args.trial:
        print("  %s: no rule is read" % ("a trial" if args.trial else "the dev parts"))
        return

    # Z: do the schools of other kinds teach a new kind with no example of it
    z = {x: em[x]["base"] - em[x]["words"] for x in OWN}
    mz = float(np.mean(list(z.values())))
    print("  Z: the schools of the other kinds %s (the set the reader has not seen, the middle of the four: base "
          "%.1f %% against %.1f %% of words, %+.1f; %s; %.1f and more -- teach, %.1f and less -- do not)" % (
              "teach a new kind with no example of it" if mz >= TEACH
              else "do not teach a new kind with no example of it" if mz <= NOT_TEACH
              else "teach a new kind a little with no example of it", mid("base"), mid("words"), mz,
              ", ".join("%s %+.1f" % (NAME[x], z[x]) for x in OWN), TEACH, NOT_TEACH))
    # M: do the kinds a reader knows make the next kind cheaper
    m = {x: em[x]["bfew"] - em[x]["few"] for x in OWN}
    mm = float(np.mean(list(m.values())))
    print("  M: the kinds a reader knows %s (the set after its first %d answers, the middle of the four: the "
          "reader of four schools %.1f %% against %.1f %% of the reader of one, %+.1f; %s; %.1f and more -- "
          "cheaper, %.1f and less -- not)" % (
              "make the next kind cheaper" if mm >= CHEAPER else "do not make the next kind cheaper"
              if mm <= NOT_CHEAPER else "make the next kind a little cheaper", FEW, mid("bfew"), mid("few"), mm,
              ", ".join("%s %+.1f" % (NAME[x], m[x]) for x in OWN), CHEAPER, NOT_CHEAPER))

    # for reading
    print()
    print("  for reading, no rule:")
    g_whole = mid("whole") - mid("words")
    share = lambda who: (mid(who) - mid("words")) / g_whole if g_whole > 0 else float("nan")  # noqa: E731
    print("    the share of the whole school of X (%+.1f over words in the middle): words and %d answers %.2f; "
          "base-X with no answer of X %.2f; base-X and %d answers %.2f; by sets (words+256, base, base+256): %s" % (
              g_whole, FEW, share("few"), share("base"), FEW, share("bfew"), "; ".join(
                  "%s %s" % (NAME[x], ", ".join(
                      "%.2f" % ((em[x][w] - em[x]["words"]) / (em[x]["whole"] - em[x]["words"]))
                      if em[x]["whole"] > em[x]["words"] else "-" for w in ("few", "base", "bfew"))) for x in OWN)))
    step_b, step_w = mid("bfew") - mid("base"), mid("few") - mid("words")
    print("    what the %d answers themselves add: %+.1f to the reader of four schools, %+.1f to words (%s)" % (
        FEW, step_b, step_w, ", ".join("%s %+.1f and %+.1f" % (
            NAME[x], em[x]["bfew"] - em[x]["base"], em[x]["few"] - em[x]["words"]) for x in OWN)))
    print("    F1 after the %d answers, the middle: %.1f %% against %.1f %%" % (
        FEW, mid("f1_bfew"), mid("f1_few")))
    only = lost = both = 0
    for x in OWN:
        a, b = of("bfew", "%s-few" % x, x), of("nfew", x, x)
        both, only, lost = both + int((a * b).sum()), only + int((a * (1 - b)).sum()), lost + int(((1 - a) * b).sum())
    print("    the pairs of answers after the %d answers, the four sets together: both right %d, only the reader of "
          "four schools %d, only the reader of one %d (such a split by chance: %.3f)" % (
              FEW, both, only, lost, V.chance(only, lost)))
    only = lost = both = 0
    for x in OWN:
        a, b = of("base", "base-%s" % x, x), of("nall", "words", x)
        both, only, lost = both + int((a * b).sum()), only + int((a * (1 - b)).sum()), lost + int(((1 - a) * b).sum())
    print("    the pairs with no answer of the set, the four sets together: both right %d, only base %d, only "
          "words %d (such a split by chance: %.3f)" % (both, only, lost, V.chance(only, lost)))
    hb = mid("home_base") - home
    print("    the home of a reader of four schools: %.1f %% in the middle against %.1f %% of words, %+.1f (%s; "
          "within %.1f -- it holds the home); after the %d answers of X %.1f %% (the files of stage 224: %.1f %%)" % (
              mid("home_base"), home, hb, "it holds the home" if hb > -HOLDS else "it pays with the home", HOLDS, FEW,
              mid("home_bfew"), mid("home_few")))
    print("    one school of three kinds against three files: on the sets it has been to school on base-X answers "
          "%.1f %% in the middle against %.1f %% of their files, %+.1f" % (
              mid("taught"), mid("files"), mid("taught") - mid("files")))
    print("    DROP and BioASQ (no school): base-X %.1f %%, base-X and %d answers %.1f %%, words %.1f %%" % (
        mid("none_base"), FEW, mid("none_bfew"), none_words))
    # the device of stage 224 with the four files of this stage in the place of its four
    pick = {c: few.route(idx[c], weight) for c in SETS}
    old = {c: pct(marks["nfew"][c][pick[c], np.arange(len(idx[c]))][:, 0]) for c in SETS}
    new = {}
    for c in SETS:
        stack = np.stack([marks["nfew"][c][0]] + [marks["bfew"][c][bfew.index("%s-few" % k)] for k in KINDS[1:]])
        new[c] = pct(stack[pick[c], np.arange(len(idx[c]))][:, 0])
    six = lambda d, shorts: float(np.mean([d[s] for s in shorts]))  # noqa: E731
    print("    under the route of stage 224 (the signatures of %d questions; the home file is words): with the four "
          "files of this stage the device answers %.1f %% at home, %.1f %% on the four sets with a file, %.1f %% on "
          "the six sets; with the files of stage 224: %.1f, %.1f and %.1f %% (every file here comes from a reader "
          "that knows the other three kinds -- four devices, one a set, read together)" % (
              FEW, new["home"], six(new, OWN), six(new, SIX), old["home"], six(old, OWN), six(old, SIX)))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    d = sub.add_parser("decide")
    d.add_argument("--questions", required=True)
    d.add_argument("--pages", required=True)
    d.add_argument("--law", required=True)
    d.add_argument("--part", choices=("dev", "test"), required=True)
    d.add_argument("--answers", required=True)
    d.add_argument("--none-all", required=True)
    d.add_argument("--none-few", required=True)
    d.add_argument("--gold-news", required=True)
    d.add_argument("--trial", action="store_true")
    args = ap.parse_args()
    decide(args)


if __name__ == "__main__":
    main()
