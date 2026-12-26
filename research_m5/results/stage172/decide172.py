"""Stage 172: a judge taught in the layout of the deed, and the loop of the search.

Every real question stands alone under the paragraph a search found for it: first (sole8 of stage 168), second and
third (pick8-2, pick8-3 of stage 169).  The device of stage 168 reads (shuf5 on first5).  Two second readers only
judge, each by its weight of "none of them" where the answer begins: found of stage 158 (on whole-6; taught where a
page holds up to five questions) and deed of this stage (on first5, the first reading of the device itself; taught
on pages of text172.py, a question alone under a paragraph that was found).

  silence    the first page only: where the judge's weight of "none of them" is above a half the device does not
             answer.  The rule S compares the judges at one number of answers: deed answers as many questions as
             found does, those where its weight is the least
  the loop   the pages in the order of the search; the first one where the judge's weight is below a threshold, the
             first page if there is none; the threshold is chosen on the dev half (the rule L)
  least      the page of the first three found where the judge's weight of "none of them" is the least (the rule R)

"Written": the device gives every byte of the answer more than a half.

    python decide172.py --part dev
    python decide172.py                 # the test half and the rules S, L, R
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage169"))
import decide169 as J  # noqa: E402  (it puts the stages it needs on the path)
import point146  # noqa: E402
import states144  # noqa: E402

D = J.D
R = os.path.join(HERE, "..")
key = lambda p: (p["uuid"], p["cond"])


def apart(none, yes, no):
    """Of the pairs (a page of yes, a page of no): the share where the page of yes has the smaller weight of "none of
    them" (a half for a tie)."""
    a = np.array([none[key(p)] for p in yes])
    b = np.array([none[key(p)] for p in no])
    if not len(a) or not len(b):
        return float("nan")
    return 100.0 * float(((a[:, None] < b[None, :]).sum() + 0.5 * (a[:, None] == b[None, :]).sum()) / (len(a) * len(b)))


def quiet(none, pages, tau=0.5):
    """The pages a judge answers from, and the pages it keeps silent on."""
    return [p for p in pages if not none[key(p)] > tau], [p for p in pages if none[key(p)] > tau]


def surest(none, pages, n):
    """The n pages where the judge's weight of "none of them" is the least (ties: the earlier)."""
    order = sorted(range(len(pages)), key=lambda i: (none[key(pages[i])], i))
    return [pages[i] for i in sorted(order[:n])]


def loop_or_silence(none, by, uuids, order, tau):
    """The loop that keeps silent when no page is below the threshold: the pages it answers from."""
    out = []
    for u in uuids:
        i = next((i for i, cond in enumerate(order) if none[(u, cond)] < tau), None)
        if i is not None:
            out.append(by[(u, order[i])])
    return out


def rules(said, n):
    """The rules S, L, R of README, by the numbers of the answers."""
    out = ["The rules of README (the test half, %d answers; shuf5 on first5 reads, deed on first5 judges)" % n]
    old, loud, new = said["S"]
    d = 100.0 * (new - old) / max(loud, 1)
    out.append("  S: of the %d questions the device answers by found it writes %.1f %% (%d); of the %d it answers by "
               "deed it writes %.1f %% (%d): %+.2f points: %s" % (
                   loud, 100.0 * old / max(loud, 1), old, loud, 100.0 * new / max(loud, 1), new, d,
                   "the judge taught in the layout of the deed keeps silent more exactly" if d >= 1.5 else
                   "the judge taught in the layout of the deed keeps silent less exactly" if d <= -1.5 else
                   "the judge taught in the layout of the deed keeps silent as exactly"))
    a, b, tau = said["L"]
    d = 100.0 * (b - a) / n
    out.append("  L: the first page %.1f %% (%d of %d), the loop by deed (the threshold %s of the dev half) %.1f %% "
               "(%d): %+.2f points: %s" % (
                   100.0 * a / n, a, n, "none" if tau > 1 else "%.2f" % tau, 100.0 * b / n, b, d,
                   "the loop takes the next page that was found" if d >= 1.5 else
                   "the loop does not take the next page" if d < 0.5 else "the loop takes the next page a little"))
    a, b = said["R"]
    d = 100.0 * (b - a) / n
    out.append("  R: the first page %.1f %% (%d of %d), the page where deed's \"none\" is the least of three %.1f %% "
               "(%d): %+.2f points: %s" % (
                   100.0 * a / n, a, n, 100.0 * b / n, b, d,
                   "the judge chooses the page" if d >= 1.5 else
                   "the judge does not choose the page" if d < 0.5 else "the judge chooses the page a little"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="test", choices=("test", "dev"))
    ap.add_argument("--data", default=os.path.join(HERE, "data"), help="heads/deed.pt, ll/deed.sole.npy")
    ap.add_argument("--sole", default=os.path.join(R, "stage168", "data"), help="sole/sole-probes.jsonl, states/sole, ll")
    ap.add_argument("--pick", default=os.path.join(R, "stage169", "data"), help="pick-probes-K.jsonl, states/pickK, ll")
    ap.add_argument("--counts", default=os.path.join(R, "stage146", "data", "word-counts.npz"))
    ap.add_argument("--first", default=os.path.join(D.POINTERS, "first5.pt"))
    ap.add_argument("--again", default=os.path.join(D.POINTERS, "shuf5.pt"))
    ap.add_argument("--old", nargs=2, metavar=("JUDGE", "FIRST"),
                    default=[os.path.join(R, "stage158", "data", "heads", "found.pt"),
                             os.path.join(D.POINTERS, "whole-6.pt")])
    ap.add_argument("--new", nargs=2, metavar=("JUDGE", "FIRST"), help="default: heads/deed.pt of --data on first5")
    args = ap.parse_args()
    new = args.new or [os.path.join(args.data, "heads", "deed.pt"), args.first]
    if args.new:
        print("A CHECK, NOT THE RUN: %s on %s stands in for the judge deed" % tuple(os.path.basename(x) for x in new))
    judges = [("found", args.old[0], args.old[1]), ("deed", new[0], new[1])]
    texts = [["sole", os.path.join(args.sole, "states", "sole"), os.path.join(args.sole, "sole", "sole-probes.jsonl"),
              os.path.join(args.sole, "ll", "shuf5.sole.npy")]]
    texts += [["pick%d" % k, os.path.join(args.pick, "states", "pick%d" % k),
               os.path.join(args.pick, "pick-probes-%d.jsonl" % k),
               os.path.join(args.pick, "ll", "shuf5.pick%d.npy" % k)] for k in (2, 3)]
    order = tuple(t[0] for t in texts)
    counts = point146.counts_of(args.counts)
    heads = {}
    head_of = lambda path: heads.setdefault(os.path.abspath(path), point146.head_of(path)[0])
    got, own, none, by = {}, {}, {name: {} for name, _, _ in judges}, {}
    for cond, folder, probes_path, ll in texts:
        with open(probes_path) as fh:
            probes = [json.loads(x) for x in fh]
        assert probes and all(p["cond"] == cond for p in probes)
        points = states144.load(folder)
        words = point146.Words(points, counts)
        got.update(D.read(args.again, head_of(args.first), [(points, words, probes, np.load(ll))]))
        for name, path, first in judges:
            none[name].update(J.judge_of(path, head_of(first), points, words, probes))
        mine = os.path.join(args.data, "ll", "deed.%s.npy" % cond)
        if not args.new and os.path.exists(mine):  # the judge as a reader: what it writes itself
            own.update(D.read(new[0], head_of(new[1]), [(points, words, probes, np.load(mine))]))
        by.update({key(p): p for p in probes})
        del points, words
    uuids = {part: [p["uuid"] for (u, c), p in by.items() if c == order[0] and p["part"] == part]
             for part in ("dev", "test")}
    for part in uuids:
        assert all((u, c) in by for u in uuids[part] for c in order), "a question is not on every page"
    mine = uuids[args.part]
    n = len(mine)
    first = [by[(u, order[0])] for u in mine]
    wrote = dict(zip((key(p) for p in first), J.written(got, first)))

    print("the pages of the search, the %s half, %d questions, each alone on its page: the answer stands in the page "
          "found %s for %s %% of the questions; in one of the first %s for %s %%" % (
              args.part, n, " / ".join(str(k + 1) for k in range(len(order))),
              " / ".join("%.1f" % (100.0 * float(np.mean([by[(u, c)]["inside"] for u in mine]))) for c in order),
              " / ".join(str(k + 1) for k in range(len(order))),
              " / ".join("%.1f" % (100.0 * float(np.mean([any(by[(u, c)]["inside"] for c in order[:k + 1])
                                                          for u in mine]))) for k in range(len(order)))))
    print("  shuf5 on first5 reads:")
    print(D.show("  the first page", D.numbers(got, first)))
    for k in range(2, len(order) + 1):
        print(D.show("  if it took the first page with the answer (of %d)" % k,
                     D.numbers(got, D.oracle(by, mine, order[:k]))))
    said, taus = {}, {}
    for judge, _, _ in judges:
        print("  %s judges:" % judge)
        for k in range(2, len(order) + 1):
            took = J.least(none[judge], by, mine, order[:k])
            later = [p for p in took if p["cond"] != order[0]]
            print(D.show("  the least \"none\" of the first %d" % k, D.numbers(got, took)) +
                  "; %d answers are taken from a later page, the answer stands in %d of those" % (
                      len(later), sum(p["inside"] for p in later)))
            print(J.pair(got, first, took, "the first page and the least \"none\" of %d" % k))
            said[(judge, "least", k)] = (sum(J.written(got, first)), sum(J.written(got, took)))
        marks = []
        for tau in D.TAUS:
            line = D.numbers(got, J.loop(none[judge], by, uuids["dev"], order, tau))
            marks.append((line[0], -line[1], -tau, tau))
        tau = taus[judge] = max(marks)[3]
        took = J.loop(none[judge], by, mine, order, tau)
        later = [p for p in took if p["cond"] != order[0]]
        print(D.show("  the loop, the threshold %s" % ("none" if tau > 1 else "%.2f" % tau), D.numbers(got, took)) +
              "; %d answers are taken from a later page, the answer stands in %d of those; %.2f pages are judged for "
              "a question" % (
                  len(later), sum(p["inside"] for p in later),
                  float(np.mean([1 + order.index(p["cond"]) if none[judge][key(p)] < tau else len(order)
                                 for p in took])) if tau <= 1 else 1.0))
        print(J.pair(got, first, took, "the first page and the loop"))
        said[(judge, "loop")] = (sum(J.written(got, first)), sum(J.written(got, took)), tau)
        if tau <= 1:
            some = loop_or_silence(none[judge], by, mine, order, tau)
            hit = sum(J.written(got, some))
            print("    the same loop, silent when no page of the three is below the threshold: the device answers %d "
                  "questions (%.1f %%) and writes %.1f %% of them (%d); of all the questions %.1f %%" % (
                      len(some), 100.0 * len(some) / n, 100.0 * hit / max(len(some), 1), hit, 100.0 * hit / n))
        loud, hush = quiet(none[judge], first)
        some = sum(J.written(got, loud))
        wrong = [p for p in first if not p["inside"]]
        print("    silence on the first page (\"none\" above a half): the device answers %d questions (%.1f %%) and "
              "writes %.1f %% of them (%d); of all the questions it writes %.1f %% (%.1f %% with no silence), %d "
              "written answers are lost; it leaves %d pages, %.1f %% of them have no answer, that is %.1f %% of the "
              "%d pages without the answer" % (
                  len(loud), 100.0 * len(loud) / n, 100.0 * some / max(len(loud), 1), some, 100.0 * some / n,
                  100.0 * sum(wrote.values()) / n, sum(J.written(got, hush)), len(hush),
                  100.0 * float(np.mean([not p["inside"] for p in hush])) if hush else 0.0,
                  100.0 * sum(not p["inside"] for p in hush) / max(len(wrong), 1), len(wrong)))
        said[(judge, "silence")] = (some, len(loud))
        print("    how far apart the judge keeps the pages (a pair of pages: the share where the first has less "
              "\"none\"): a page with the answer and a page without it, found %s: %s %%; on the first page, an answer "
              "the device writes and one it does not: %.1f %%" % (
                  " / ".join(str(k + 1) for k in range(len(order))),
                  " / ".join("%.1f" % apart(none[judge], [by[(u, c)] for u in mine if by[(u, c)]["inside"]],
                                            [by[(u, c)] for u in mine if not by[(u, c)]["inside"]]) for c in order),
                  apart(none[judge], [p for p in first if wrote[key(p)]], [p for p in first if not wrote[key(p)]])))
    old, loud = said[("found", "silence")]
    sure = surest(none["deed"], first, loud)
    new_hit = sum(J.written(got, sure))
    print("  at one number of answers (%d, as many as found answers): by found the device writes %.1f %% of them "
          "(%d), by deed %.1f %% (%d); the answer stands in the page of %.1f %% and %.1f %% of them" % (
              loud, 100.0 * old / max(loud, 1), old, 100.0 * new_hit / max(loud, 1), new_hit,
              100.0 * float(np.mean([p["inside"] for p in quiet(none["found"], first)[0]])) if loud else 0.0,
              100.0 * float(np.mean([p["inside"] for p in sure])) if sure else 0.0))
    for share in (0.5, 0.6, 0.7, 0.8, 0.9):
        k = int(round(share * n))
        print("    the %d surest questions (%.0f %%): by found written %.1f %%, by deed %.1f %%" % (
            k, 100.0 * share, 100.0 * sum(J.written(got, surest(none["found"], first, k))) / max(k, 1),
            100.0 * sum(J.written(got, surest(none["deed"], first, k))) / max(k, 1)))
    if own:
        print("  the judge deed as a reader (no rule):")
        for c in order:
            pages = [by[(u, c)] for u in mine]
            if all(key(p) in own for p in pages):
                print(D.show("  deed reads the page found %d" % (1 + order.index(c)), D.numbers(own, pages)) +
                      "; shuf5 writes %.1f %%" % (100.0 * sum(J.written(got, pages)) / n))
        if all(key(p) in own for p in first):
            x, y = J.written(got, first), J.written(own, first)
            a, b = sum(i and not j for i, j in zip(x, y)), sum(j and not i for i, j in zip(x, y))
            print("    the first page: both write %d, only shuf5 %d, only deed %d (%+.2f points; a split this uneven "
                  "by chance: %.4f)" % (sum(i and j for i, j in zip(x, y)), a, b, 100.0 * (b - a) / n, J.sign(a, b)))
    if args.part != "test":
        print("the rules of README are applied to the test half only")
        return
    said["S"] = (old, loud, new_hit)
    said["L"] = said[("deed", "loop")]
    said["R"] = said[("deed", "least", 3)]
    for line in rules(said, n):
        print(line)


if __name__ == "__main__":
    main()
