"""Stage 206: the decision.  A ladder of frozen nets under one reader: over the frozen states of every net a reader
of the shape of blind was taught in the school of SQuAD (ladder206.sh), and the pair answered the questions of
SQuAD alone under their pages (alone8) and the questions of the five other sets of stage 188.  An answer is scored
by the rules of SQuAD against every answer of the list of its question.

    python decide206.py --work WORK --nets NET [NET ...] [--trial]

--work    the folder of ladder206.sh: gold.json, other/, logs/, nets/NET/answers/reader.{alone,o1,o2}.jsonl
--trial   the dev parts only, and of them the questions the trial has answered; no rule is read
"""
import argparse
import json
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.environ.get("MX_RESULTS") or os.path.join(HERE, ".."), "stage188"))
from decide188 import SETS, pct, rows, scores_of  # noqa: E402  (it puts stage 175 on the path)

BROAD, NARROW, SAME, REPEAT, LIFTS, NOTHING = 0.55, 0.47, 3.0, 2.0, 1.5, 0.5
FIVE = tuple(short for short, _, _ in SETS)
NAME = {short: name for short, name, _ in SETS}
# the numbers of the processor, the test parts, the exact match: at home; the five sets in the order of FIVE
CELL = dict(what="the device: the cell dm-256 and blind (stages 177, 188)", weights=1364441, home=56.1,
            five=(39.2, 28.9, 6.1, 18.6, 28.0))
WHOLE = dict(what="the reference: GPT-2 small taught whole in the same school, it writes its answer (stages 165, "
                  "188)",
             weights=124439808, home=54.2, five=(57.3, 27.5, 12.2, 33.6, 33.0))
TINY = dict(home=58.1, five=(41.0, 30.1, 6.2, 19.2, 25.1))  # the pair of stage 205 on the processor (rule H)
# for reading: what else the processor has measured -- the two lowest rungs and the same two nets taught whole
KNOWN = (
    dict(what="on the processor: BERT-tiny frozen and the reader (stage 205)", weights=4369408, home=TINY["home"],
         five=TINY["five"]),
    dict(what="on the processor: BERT-mini frozen and the reader (stage 207)", weights=11104768,
         **dict(home=61.47, five=(44.37, 35.48, 9.89, 22.67, 26.77))),
    dict(what="BERT-tiny taught whole in the same school (stages 184, 200)", weights=4369666, home=37.1,
         five=(23.0, 22.4, 3.6, 15.0, 14.4)),
    dict(what="BERT-mini taught whole in the same school (stages 184, 200)", weights=11105282, home=63.0,
         five=(46.6, 36.2, 9.8, 30.1, 31.6)),
)


def chance(a, b):
    """How often a split at least as uneven as a against b comes by chance when both sides are equally likely
    (whole numbers all the way: the split of thousands of questions does not fit a float)."""
    n, k = a + b, min(a, b)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def middle(five):
    return float(np.mean(five))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--nets", nargs="+", required=True)
    ap.add_argument("--trial", action="store_true")
    args = ap.parse_args()
    W = args.work
    with open(os.path.join(W, "gold.json")) as fh:
        gold = json.load(fh)
    with open(os.path.join(W, "other", "gold.json")) as fh:
        gold.update(json.load(fh))
    probes = {}
    for n in (1, 2):
        for p in rows(os.path.join(W, "other", "other-probes-%d.jsonl" % n)):
            probes[p["uuid"]] = p
    for p in rows(os.path.join(W, "texts", "alone-probes.jsonl")):
        probes[p["uuid"]] = dict(p, cond="alone")
    parts = ("dev",) if args.trial else ("dev", "test")
    said, about = {}, {}
    for net in args.nets:
        said[net] = {}
        for text in ("alone", "o1", "o2"):
            for a in rows(os.path.join(W, "nets", net, "answers", "reader.%s.jsonl" % text)):
                assert a["uuid"] not in said[net]
                said[net][a["uuid"]] = a
        about[net] = dict(weights=0, way="?", taught="")
        log = os.path.join(W, "logs", "states-%s-alone.log" % net)
        if os.path.exists(log):
            with open(log) as fh:
                found = re.search(r"\((\d+) weights, nothing taught; it reads (one way|both ways)\).* states of "
                                  r"(\d+) numbers( \(the basis)?", fh.read())
            if found:
                about[net].update(weights=int(found.group(1)), way=found.group(2), width=int(found.group(3)),
                                  basis=bool(found.group(4)))
        log = os.path.join(W, "logs", "teach-%s.log" % net)
        if os.path.exists(log):
            with open(log) as fh:
                lines = fh.read().split("\n")
            about[net]["taught"] = " ".join(
                s for s in (next((re.sub(r".*teach on (\S+) .*", r"taught on \1", x) for x in lines
                                  if "SPAN177 teach on" in x), ""),
                            next((re.sub(r".*kept (epoch \d+ of \d+).*", r"kept \1", x) for x in lines
                                  if "teach done" in x), "")) if s)

    def keys_of(cond, part, net):
        keys = sorted(u for u, p in probes.items() if p["cond"] == cond and p["part"] == part)
        if args.trial:
            keys = [u for u in keys if u in said[net]]
        else:
            assert all(u in said[net] for u in keys), "%s has not answered all of %s, %s" % (net, cond, part)
        return keys

    def marks(net, keys):
        return np.array([scores_of(said[net][u]["answer"], gold[u]) for u in keys]).reshape(-1, 2)

    print("Stage 206: a ladder of frozen nets under one reader -- over the frozen states of a pre-trained net that "
          "nobody taught to answer, the reader of the device (340 722 weights) is taught as blind was; the pair "
          "answers the questions of SQuAD and of five other sets")
    print()
    for net in args.nets:
        a = about[net]
        print("  %-8s %11d weights, reads %s; a state is %s numbers%s; the reader: %s" % (
            net + ":", a["weights"], a["way"], a.get("width", "?"),
            " (the two last layers in a basis of the first school text)" if a.get("basis") else
            " (the two last layers as they are)", a["taught"] or "?"))
    print()
    home, five = {}, {}
    for part in parts:
        home[part], five[part] = {}, {}
        print("  the %s part, the exact match (at home also F1); the five other sets; their middle; what the pair "
              "keeps of its home number:" % part)
        print("    %-8s %14s   %s   %6s  %5s" % (
            "", "at home", "  ".join("%6s" % s for s in FIVE), "middle", "keeps"))
        for net in args.nets:
            keys = keys_of("alone", part, net)
            got = marks(net, keys) if keys else np.zeros((0, 2))
            home[part][net] = pct(got[:, 0])
            line, vals = [], []
            for short in FIVE:
                keys = keys_of(short, part, net)
                if keys:
                    vals.append(pct(marks(net, keys)[:, 0]))
                    line.append("%6.1f" % vals[-1])
                else:
                    line.append("%6s" % "-")
            whole = len(vals) == len(FIVE)
            five[part][net] = tuple(vals) if whole else None
            mid = middle(vals) if vals else float("nan")
            print("    %-8s %5.1f / %5.1f   %s   %6.1f%s %5s" % (
                net + ":", home[part][net], pct(got[:, 1]), "  ".join(line), mid, " " if whole else "*",
                "%.2f" % (mid / home[part][net]) if home[part][net] > 0 else "-"))
        if part == "test":
            for ref in (CELL, WHOLE) + KNOWN:
                print("    %-8s %5.1f           %s   %6.1f  %5.2f   %s, %d weights" % (
                    "", ref["home"], "  ".join("%6.1f" % v for v in ref["five"]), middle(ref["five"]),
                    middle(ref["five"]) / ref["home"], ref["what"], ref["weights"]))
        print()
    if args.trial:
        print("  a trial: the first bytes of the texts, a few blocks of the school, the dev parts only (* the middle "
              "of the sets that have questions there); no rule is read")
        return
    h, f = home["test"], five["test"]
    mid = {net: middle(f[net]) for net in args.nets}
    share = {net: mid[net] / h[net] for net in args.nets}
    both = [net for net in args.nets if about[net]["way"] == "both ways"]
    one = [net for net in args.nets if about[net]["way"] == "one way"]
    if "tiny" in args.nets and TINY:
        gaps = (h["tiny"] - TINY["home"], mid["tiny"] - middle(TINY["five"]))
        print("  H: the numbers of the processor %s (the smallest net: at home %.1f %% against %.1f %% on the "
              "processor, %+.1f; in the middle of the five sets %.1f %% against %.1f %%, %+.1f; the threshold is "
              "%.1f)" % ("are repeated" if max(abs(g) for g in gaps) <= REPEAT else "are not repeated",
                         h["tiny"], TINY["home"], gaps[0], mid["tiny"], middle(TINY["five"]), gaps[1], REPEAT))
    else:
        print("  H: not read (the smallest net is not here, or its numbers of the processor are not written in)")
    if both:
        best = max(both, key=lambda net: about[net]["weights"])  # the largest net of the ladder
        print("  L: the frozen states of a large net that reads both ways %s (%s keeps %.2f of its home number: "
              "%.1f %% in the middle of the five sets of its %.1f %% at home; the device keeps %.2f, the reference "
              "%.2f; %.2f and more is to carry the breadth, %.2f and less is not to); the shares: %s" % (
                  "carry the breadth" if share[best] >= BROAD else (
                      "do not carry the breadth" if share[best] <= NARROW else "carry a little of the breadth"),
                  best, share[best], mid[best], h[best], middle(CELL["five"]) / CELL["home"],
                  middle(WHOLE["five"]) / WHOLE["home"], BROAD, NARROW,
                  ", ".join("%s %.2f" % (net, share[net]) for net in both)))
        gap = mid[best] - middle(CELL["five"])
        print("  F: %s frozen under the small reader answers the questions of other people %s the device (%+.1f "
              "points in the middle of the five sets: %.1f %% against %.1f %%; at home %.1f %% against %.1f %%, "
              "%+.1f; the threshold is %.1f)" % (
                  best, "more often than" if gap >= SAME else ("less often than" if gap <= -SAME else "as often as"),
                  gap, mid[best], middle(CELL["five"]), h[best], CELL["home"], h[best] - CELL["home"], SAME))
    if len(both) >= 2:
        lo, hi = min(both, key=lambda net: about[net]["weights"]), max(both, key=lambda net: about[net]["weights"])
        steps = math.log2(about[hi]["weights"] / about[lo]["weights"])
        step = (mid[hi] - mid[lo]) / steps
        print("  S: with the size of the frozen net the reading of the questions of other people %s (%+.2f points "
              "of the middle of the five sets a doubling of the weights: %s %.1f %%, %s %.1f %%, %.1f doublings "
              "apart; %.1f and more is to grow, %.1f and less is not to); at home %+.2f a doubling" % (
                  "grows" if step >= LIFTS else ("does not grow" if step <= NOTHING else "grows a little"), step,
                  lo, mid[lo], hi, mid[hi], steps, LIFTS, NOTHING, (h[hi] - h[lo]) / steps))
    for net in one:
        gap = mid[net] - middle(WHOLE["five"])
        print("  G: %s frozen under the small reader answers the questions of other people %s the same kind of net "
              "taught whole (%+.1f points in the middle of the five sets: %.1f %% against %.1f %%; at home %.1f %% "
              "against %.1f %%; it keeps %.2f against %.2f; the threshold is %.1f)" % (
                  net, "more often than" if gap >= SAME else ("less often than" if gap <= -SAME else "as often as"),
                  gap, mid[net], middle(WHOLE["five"]), h[net], WHOLE["home"], share[net],
                  middle(WHOLE["five"]) / WHOLE["home"], SAME))
    print("  for reading: against the device (the cell dm-256), the middle of the five sets and home: %s" % ", ".join(
        "%s %+.1f and %+.1f" % (net, mid[net] - middle(CELL["five"]), h[net] - CELL["home"]) for net in args.nets))
    print("  for reading: a set by a set against the device: %s" % "; ".join("%s: %s" % (net, ", ".join(
        "%s %+.1f" % (NAME[s], f[net][i] - CELL["five"][i]) for i, s in enumerate(FIVE))) for net in args.nets))
    if len(args.nets) >= 2:
        a, b = args.nets[0], args.nets[-1]
        keys = [u for part_keys in (keys_of(s, "test", a) for s in FIVE) for u in part_keys]
        x, y = marks(a, keys)[:, 0], marks(b, keys)[:, 0]
        only, lost = int((y * (1 - x)).sum()), int(((1 - y) * x).sum())
        print("  for reading: the last net against the first on the %d questions of the five sets: both right %d, "
              "only %s %d, only %s %d (such a split by chance: %.3f)" % (
                  len(keys), int((x * y).sum()), b, only, a, lost, chance(only, lost)))


if __name__ == "__main__":
    main()
