"""Stage 169: the loop of the search with a judge kept apart, where the place of a question says nothing.

Every real question stands alone under the paragraph a search found for it: first (sole8 of stage 168), second and
third (pick8-2, pick8-3 of text169.py).  One second reader reads; another one (found of stage 158, taught to know a
page without the answer) only judges: its weight of "none of them" where the answer begins says whether this page
is to be answered from.  Stage 158 saw this after its run, in the layout of the school and with two pages; here it
is asked by rules named before.

  least      the page of the first K found where the judge's weight of "none of them" is the least (the rule: K = 3)
  the loop   the pages in the order of the search; the first one where the judge's weight is below a threshold, the
             first page if there is none; the threshold is chosen on the dev half (no rule)
  silence    the first page only: where the judge's weight of "none of them" is above a half the device does not
             answer.  How many questions it still answers and how many of those it writes

"Written": the device gives every byte of the answer more than a half.

    python decide169.py --part dev
    python decide169.py                 # the test half and the rules J, O, M
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage158"))
import decide158 as D  # noqa: E402  (it puts the stages it needs on the path)
import decide144  # noqa: E402
import point146  # noqa: E402
import point148  # noqa: E402
import states144  # noqa: E402

R = os.path.join(HERE, "..")
LN2 = math.log(2.0)
ORDER = ("sole", "pick2", "pick3")


def sign(a, b):
    """The chance of a split this uneven or more of a + b answers, when each falls either way alike."""
    n, k = a + b, min(a, b)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n) if n else 1.0


def judge_of(path, head, points, words, probes):
    """(uuid, cond) -> the weight of "none of them" a second reader gives where the answer begins."""
    reader, kept = point148.again_of(path)
    seen = point148.look(head, reader, points, words, probes, kept["tau"])[1]
    return {k: float(v[0]) for k, v in seen.items()}


def least(none, by, uuids, order):
    return [by[(u, min(order, key=lambda cond: none[(u, cond)]))] for u in uuids]


def loop(none, by, uuids, order, tau):
    return [by[(u, order[next((i for i, cond in enumerate(order) if none[(u, cond)] < tau), 0)])] for u in uuids]


def written(got, probes):
    return [bool(got[(p["uuid"], p["cond"])][1]) for p in probes]


def pair(got, a, b, label):
    """The same questions with the page a and the page b."""
    x, y = written(got, a), written(got, b)
    only_a = sum(i and not j for i, j in zip(x, y))
    only_b = sum(j and not i for i, j in zip(x, y))
    return "    %s: of %d answers both ways wrote %d, only the first page %d, only the page taken %d (%+.2f points; a " \
           "split this uneven by chance: %.4f)" % (label, len(x), sum(i and j for i, j in zip(x, y)), only_a, only_b,
                                                    100.0 * (only_b - only_a) / len(x), sign(only_a, only_b))


def rules(said, name, n):
    """The rules J, O, M of README, by the numbers of the answers."""
    out = ["The rules of README (the test half, %d answers; %s reads)" % (n, name)]
    a, b, _ = said[(name, "found", 3)]
    d = 100.0 * (b - a) / n
    out.append("  J: the first page %.1f %% (%d of %d), the page the judge found takes of three %.1f %% (%d): %+.2f "
               "points: %s" % (100.0 * a / n, a, n, 100.0 * b / n, b, d,
                               "with a judge kept apart the device takes the next page that was found" if d >= 1.5 else
                               "with a judge kept apart the device does not take the next page" if d < 0.5 else
                               "with a judge kept apart the device takes the next page a little"))
    a, b, _ = said[(name, name, 3)]
    d = 100.0 * (b - a) / n
    out.append("  O: the first page %.1f %% (%d of %d), the page the reader itself takes of three %.1f %% (%d): "
               "%+.2f points: %s" % (100.0 * a / n, a, n, 100.0 * b / n, b, d,
                                     "the reader chooses the page by itself too" if d >= 0.5 else
                                     "the reader cannot choose the page by itself" if d <= -0.5 else
                                     "the reader chooses no better than the first page"))
    some, loud, every, _ = said[(name, "found", "silence")]
    d = 100.0 * some / max(loud, 1) - 100.0 * every / n
    out.append("  M: of all the %d questions the device writes %.1f %% (%d); of the %d it answers by the judge it "
               "writes %.1f %% (%d): %+.2f points: %s" % (
                   n, 100.0 * every / n, every, loud, 100.0 * some / max(loud, 1), some, d,
                   "silence by the judge cleans the answers" if d >= 3.0 else
                   "silence by the judge does not clean the answers" if d < 1.0 else
                   "silence by the judge cleans the answers a little"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="test", choices=("test", "dev"))
    ap.add_argument("--data", default=os.path.join(HERE, "data"), help="pick-probes-K.jsonl, states/pickK, ll")
    ap.add_argument("--sole", default=os.path.join(R, "stage168", "data"), help="sole/sole-probes.jsonl, states/sole, ll")
    ap.add_argument("--counts", default=os.path.join(R, "stage146", "data", "word-counts.npz"))
    ap.add_argument("--judge", default=os.path.join(R, "stage158", "data", "heads", "found.pt"))
    ap.add_argument("--judge-first", default=os.path.join(D.POINTERS, "whole-6.pt"))
    ap.add_argument("--reader", nargs=3, action="append", metavar=("NAME", "FIRST", "AGAIN"),
                    help="a device that reads (default: five on whole-6, and shuf5 on first5 of stage 168 if kept)")
    ap.add_argument("--text", nargs=4, action="append", metavar=("COND", "STATES", "PROBES", "LL"),
                    help="a check: a text that stands in for a page of the search; LL is FILE:COND -- the readings "
                         "(%%s: the reader) and the answers of the text that are taken")
    args = ap.parse_args()
    readers = args.reader
    if not readers:
        readers = [["five", os.path.join(D.POINTERS, "whole-6.pt"), os.path.join(D.POINTERS, "five.pt")]]
        mine = os.path.join(args.sole, "heads")
        if os.path.exists(os.path.join(mine, "shuf5.pt")) and os.path.exists(os.path.join(mine, "first5.pt")) \
                and os.path.exists(os.path.join(args.sole, "ll", "shuf5.sole.npy")) \
                and os.path.exists(os.path.join(args.data, "ll", "shuf5.pick3.npy")):
            readers.append(["shuf5", os.path.join(mine, "first5.pt"), os.path.join(mine, "shuf5.pt")])
    texts = args.text
    if texts:
        print("A CHECK, NOT THE RUN: other texts stand in for the pages of the search")
    else:
        texts = [["sole", os.path.join(args.sole, "states", "sole"), os.path.join(args.sole, "sole", "sole-probes.jsonl"),
                  "sole"]]
        texts += [["pick%d" % k, os.path.join(args.data, "states", "pick%d" % k),
                   os.path.join(args.data, "pick-probes-%d.jsonl" % k), "pick%d" % k] for k in (2, 3)]
    order = tuple(t[0] for t in texts)
    counts = point146.counts_of(args.counts)
    heads = {}
    head_of = lambda path: heads.setdefault(path, point146.head_of(path)[0])
    got, none, by = {r[0]: {} for r in readers}, {r[0]: {} for r in readers}, {}
    none["found"] = {}
    for cond, folder, probes_path, llname in texts:
        with open(probes_path) as fh:
            probes = [json.loads(x) for x in fh]
        if args.text:  # LLNAME is FILE:COND -- the readings (%s: the reader) and the answers of the text to take
            probes = [dict(p, cond=cond) for p in probes if p["cond"] == llname.split(":")[1]]
        assert probes and all(p["cond"] == cond for p in probes)
        points = states144.load(folder)
        words = point146.Words(points, counts)
        for name, first, again in readers:
            ll = llname.split(":")[0] % name if args.text else os.path.join(
                args.sole if cond == "sole" else args.data, "ll", "%s.%s.npy" % (name, cond))
            rows = D.read(again, head_of(first), [(points, words, probes, np.load(ll))])
            got[name].update(rows)
            none[name].update({k: v[2] for k, v in rows.items()})
        none["found"].update(judge_of(args.judge, head_of(args.judge_first), points, words, probes))
        by.update({(p["uuid"], p["cond"]): p for p in probes})
        del points, words
    uuids = {part: [p["uuid"] for (u, c), p in by.items() if c == order[0] and p["part"] == part]
             for part in ("dev", "test")}
    for part in uuids:
        assert all((u, c) in by for u in uuids[part] for c in order), "a question is not on every page"
    mine = uuids[args.part]
    first = [by[(u, order[0])] for u in mine]

    print("the pages of the search, the %s half, %d questions, each alone on its page: the answer stands in the page "
          "found %s for %s %% of the questions; in one of the first %s for %s %%" % (
              args.part, len(mine), " / ".join(str(k + 1) for k in range(len(order))),
              " / ".join("%.1f" % (100.0 * float(np.mean([by[(u, c)]["inside"] for u in mine]))) for c in order),
              " / ".join(str(k + 1) for k in range(len(order))),
              " / ".join("%.1f" % (100.0 * float(np.mean([any(by[(u, c)]["inside"] for c in order[:k + 1])
                                                          for u in mine]))) for k in range(len(order)))))
    said = {}
    for name, _, _ in readers:
        for judge in (name, "found"):
            who = "itself" if judge == name else judge
            print("  %s reads, %s judges:" % (name, who))
            print(D.show("  the first page", D.numbers(got[name], first)))
            for k in range(2, len(order) + 1):
                took = least(none[judge], by, mine, order[:k])
                later = [p for p in took if p["cond"] != order[0]]
                print(D.show("  the least \"none\" of the first %d" % k, D.numbers(got[name], took)) +
                      "; %d answers are taken from a later page, the answer stands in %d of those" % (
                          len(later), sum(p["inside"] for p in later)))
                print(pair(got[name], first, took, "the first page and the least \"none\" of %d" % k))
                said[(name, judge, k)] = (sum(written(got[name], first)), sum(written(got[name], took)), len(mine))
            marks = []
            for tau in D.TAUS:
                line = D.numbers(got[name], loop(none[judge], by, uuids["dev"], order, tau))
                marks.append((line[0], -line[1], -tau, tau))
            tau = max(marks)[3]
            took = loop(none[judge], by, mine, order, tau)
            later = [p for p in took if p["cond"] != order[0]]
            print(D.show("  the loop, the threshold %s" % ("none" if tau > 1 else "%.2f" % tau),
                         D.numbers(got[name], took)) + "; %d answers are taken from a later page, the answer stands "
                  "in %d of those; %.2f pages are judged for a question" % (
                      len(later), sum(p["inside"] for p in later),
                      float(np.mean([1 + order.index(p["cond"]) if none[judge][(p["uuid"], p["cond"])] < tau
                                     else len(order) for p in took])) if tau <= 1 else 1.0))
            for k in range(2, len(order) + 1):
                print(D.show("  if it took the first page with the answer (of %d)" % k,
                             D.numbers(got[name], D.oracle(by, mine, order[:k]))))
    wrong = [p for p in first if not p["inside"]]
    print("silence on the first page, the %s half: where the judge's weight of \"none of them\" is above a half the "
          "device does not answer; %d questions, %d pages without the answer" % (args.part, len(first), len(wrong)))
    key = lambda p: (p["uuid"], p["cond"])
    for name, _, _ in readers:
        for judge in (name, "found"):
            quiet = [p for p in first if none[judge][key(p)] > 0.5]
            loud = [p for p in first if not none[judge][key(p)] > 0.5]
            every, some = written(got[name], first), written(got[name], loud)
            said[(name, judge, "silence")] = (sum(some), len(loud), sum(every), len(first))
            print("  %s reads, %s judges: the device answers %d questions (%.1f %%) and writes %.1f %% of them; of all "
                  "the questions it writes %.1f %% (%.1f %% with no silence), %d written answers are lost; it leaves %d "
                  "pages, %.1f %% of them have no answer, that is %.1f %% of the pages without the answer" % (
                      name, "itself" if judge == name else judge, len(loud), 100.0 * len(loud) / len(first),
                      100.0 * sum(some) / max(len(loud), 1), 100.0 * sum(some) / len(first),
                      100.0 * sum(every) / len(first), sum(written(got[name], quiet)), len(quiet),
                      100.0 * float(np.mean([not p["inside"] for p in quiet])) if quiet else 0.0,
                      100.0 * sum(not p["inside"] for p in quiet) / max(len(wrong), 1)))
    if args.part != "test" or args.text or len(order) != 3:
        print("the rules of README are applied to the test half of the run only")
        return
    for line in rules(said, readers[0][0], len(mine)):
        print(line)


if __name__ == "__main__":
    main()
