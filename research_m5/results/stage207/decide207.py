"""Stage 207: the decision.  One rung of the ladder of stage 206 on the processor: BERT-mini as it was pre-trained
(frozen, nobody taught it to answer) and the reader of the device taught over its states (ladder206.sh), next to

    cell    the device: the cell dm-256 and blind (stages 177, 188)
    whole   the same BERT-mini taught whole in the same school; it reads the question and the page together
            (stages 184, 200)
    small   BERT-tiny frozen under the same reader (stage 205), when its answers are there

Each answers the questions of SQuAD alone under their pages (alone8) and the questions of the five other sets of
stage 188.  An answer is scored by the rules of SQuAD against every answer of the list of its question.

    python decide207.py --work WORK --wide ANSWERS199 --whole-home FILE --whole-other PATTERN [--small ANSWERS205]
                        [--net mini] [--trial]

--work         the folder of ladder206.sh: gold.json, other/, texts/, logs/ and
               nets/NET/answers/reader.{alone,o1,o2}.jsonl
--wide         the folder with blind.alone.jsonl, blind.o1.jsonl, blind.o2.jsonl (the device)
--whole-home   the answers of the net taught whole on alone8 (the test half)
--whole-other  its answers on the two texts of the five sets, with {} in the place of o1 and o2
--small        the folder with tiny.alone.jsonl, tiny.o1.jsonl, tiny.o2.jsonl (stage 205); left out when not there
--trial        the dev parts only, and of them the questions the pair has answered; no rule is read
"""
import argparse
import json
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage188"))
sys.path.insert(0, os.path.join(HERE, "..", "stage199"))
from decide188 import SETS, pct, rows, scores_of  # noqa: E402  (it puts stage 175 on the path)
from kinds199 import thing  # noqa: E402

BROAD, NARROW, SAME = 0.55, 0.47, 3.0
FIVE = tuple(short for short, _, _ in SETS)
NAME = {short: name for short, name, _ in SETS}
REFERENCE = dict(home=54.2, five=(57.3, 27.5, 12.2, 33.6, 33.0))  # GPT-2 small taught whole, the test parts
WHAT = dict(pair="the net frozen and the reader of the device over its states (this stage)",
            cell="the device: the cell dm-256 and blind",
            whole="the same net taught whole in the same school (stages 184, 200)",
            small="BERT-tiny frozen under the same reader (stage 205)")
TINY = 4369408  # the weights of BERT-tiny as it is read by stages 205 and 206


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
    ap.add_argument("--net", default="mini")
    ap.add_argument("--wide", required=True)
    ap.add_argument("--whole-home", required=True)
    ap.add_argument("--whole-other", required=True)
    ap.add_argument("--small", default="")
    ap.add_argument("--trial", action="store_true")
    args = ap.parse_args()
    W, net = args.work, args.net
    with open(os.path.join(W, "gold.json")) as fh:
        gold = json.load(fh)
    with open(os.path.join(W, "other", "gold.json")) as fh:
        gold.update(json.load(fh))
    probes = {}
    for n in (1, 2):
        for p in rows(os.path.join(W, "other", "other-probes-%d.jsonl" % n)):
            assert p["uuid"] not in probes
            probes[p["uuid"]] = p
    for p in rows(os.path.join(W, "texts", "alone-probes.jsonl")):
        assert p["uuid"] not in probes
        probes[p["uuid"]] = dict(p, cond="alone")
    files = dict(
        pair=[os.path.join(W, "nets", net, "answers", "reader.%s.jsonl" % text) for text in ("alone", "o1", "o2")],
        cell=[os.path.join(args.wide, "blind.%s.jsonl" % text) for text in ("alone", "o1", "o2")],
        whole=[args.whole_home, args.whole_other.format("o1"), args.whole_other.format("o2")])
    if args.small:
        small = [os.path.join(args.small, "tiny.%s.jsonl" % text) for text in ("alone", "o1", "o2")]
        if all(os.path.exists(f) for f in small):
            files["small"] = small
    who_all = [who for who in ("pair", "cell", "whole", "small") if who in files]
    said = {}
    for who in who_all:
        said[who] = {}
        for f in files[who]:
            for a in rows(f):
                assert a["uuid"] not in said[who], (who, a["uuid"])
                said[who][a["uuid"]] = a
    parts = ("dev",) if args.trial else ("dev", "test")

    def keys_of(cond, part):
        keys = sorted(u for u, p in probes.items() if p["cond"] == cond and p["part"] == part)
        if args.trial:
            keys = [u for u in keys if u in said["pair"]]
        return keys

    def marks(who, keys):
        if not keys or not all(u in said[who] for u in keys):
            return None
        return np.array([scores_of(said[who][u]["answer"], gold[u]) for u in keys]).reshape(-1, 2)

    def split(a, b, keys):
        x, y = marks(a, keys)[:, 0], marks(b, keys)[:, 0]
        only, lost = int((x * (1 - y)).sum()), int(((1 - x) * y).sum())
        return "both right %d, only the %s %d, only the %s %d (such a split by chance: %.3f)" % (
            int((x * y).sum()), a, only, b, lost, chance(only, lost))

    weights, width, basis = 0, "?", False
    log = os.path.join(W, "logs", "states-%s-alone.log" % net)
    if os.path.exists(log):
        with open(log) as fh:
            found = re.search(r"\((\d+) weights, nothing taught; it reads (one way|both ways)\).* states of "
                              r"(\d+) numbers( \(the basis)?", fh.read())
        if found:
            weights, width, basis = int(found.group(1)), found.group(3), bool(found.group(4))
    print("Stage 207: a rung of the ladder on the processor -- the reader of the device (340 722 weights) over the "
          "frozen states of the net %s (%d weights, nobody taught it to answer; a state is %s numbers%s), next to "
          "the device and to the same net taught whole" % (
              net, weights, width, ": the two last layers in a basis of the first school text" if basis else ""))
    print()
    log = os.path.join(W, "logs", "teach-%s.log" % net)
    if os.path.exists(log):
        with open(log) as fh:
            for line in fh.read().split("\n"):
                if line.startswith(("SPAN177 teach on", "epoch ", "SPAN177 teach done")):
                    print("  the school of the reader: %s" % line[:260])
        print()
    for who in who_all:
        print("  %-6s %s" % (who + ":", WHAT[who]))
    print()
    home, five, kind = {}, {}, {}
    for part in parts:
        home[part], five[part], kind[part] = {}, {}, {}
        print("  the %s part, the exact match (at home also F1); the five other sets; their middle; what is kept "
              "of the home number:" % part)
        print("    %-7s %14s   %s   %6s  %5s" % ("", "at home", "  ".join("%6s" % s for s in FIVE), "middle",
                                                "keeps"))
        for who in who_all:
            got = marks(who, keys_of("alone", part))
            home[part][who] = pct(got[:, 0]) if got is not None else None
            vals, line, kinds = [], [], {}
            for short in FIVE:
                keys = keys_of(short, part)
                got5 = marks(who, keys)
                if got5 is None:
                    line.append("%6s" % "-")
                else:
                    vals.append(pct(got5[:, 0]))
                    line.append("%6.1f" % vals[-1])
                    kinds[short] = pct([thing(said[who][u]["answer"]) == thing(gold[u][0]) for u in keys])
            whole_set = len(vals) == len(FIVE)
            five[part][who] = tuple(vals) if whole_set else None
            kind[part][who] = kinds
            mid = middle(vals) if vals else float("nan")
            print("    %-7s %s   %s   %6.1f%s %5s" % (
                who + ":", "%5.1f / %5.1f" % (home[part][who], pct(got[:, 1])) if got is not None else "%13s" % "-",
                "  ".join(line), mid, " " if whole_set else "*",
                "%.2f" % (mid / home[part][who]) if home[part][who] else "-"))
        if part == "test":
            print("    %-7s %5.1f           %s   %6.1f  %5.2f   GPT-2 small taught whole in the same school, it "
                  "writes its answer (stages 165, 188)" % (
                      "", REFERENCE["home"], "  ".join("%6.1f" % v for v in REFERENCE["five"]),
                      middle(REFERENCE["five"]), middle(REFERENCE["five"]) / REFERENCE["home"]))
        print("    the answer is a thing of the kind of the answer people gave (a number, a name, a common word), "
              "per cent of the questions: %s" % "; ".join("%s: %s" % (NAME[s], ", ".join(
                  "%s %.1f" % (who, kind[part][who][s]) for who in who_all if s in kind[part][who])) for s in FIVE))
        print()
    if args.trial:
        print("  a trial: the dev parts only, and of them the questions the pair has answered (* the middle of the "
              "sets that have questions there); no rule is read")
        return
    h, f = home["test"], five["test"]
    for who in ("pair", "cell", "whole"):
        assert h[who] is not None and f[who] is not None, "%s has not answered all of the test parts" % who
    mid = {who: middle(f[who]) for who in who_all if f[who] is not None}
    share = {who: mid[who] / h[who] for who in mid if h[who]}
    keys_home = keys_of("alone", "test")
    keys_five = [u for s in FIVE for u in keys_of(s, "test")]
    print("  the pairs of answers, the test parts:")
    for other in [who for who in ("cell", "whole", "small") if who in mid and h.get(who) is not None]:
        print("    at home, %d questions, the pair and the %s: %s" % (
            len(keys_home), other, split("pair", other, keys_home)))
        print("    the five sets, %d questions, the pair and the %s: %s" % (
            len(keys_five), other, split("pair", other, keys_five)))
    print()
    print("  D: the frozen states of the net %s (of its %.1f %% at home the reader over them keeps %.2f on the "
          "questions of other people, %.1f %% in the middle of the five sets; the device keeps %.2f, the same net "
          "taught whole %.2f, the reference %.2f; %.2f and more is to carry the breadth, %.2f and less is not to)" % (
              "carry the breadth" if share["pair"] >= BROAD else (
                  "do not carry the breadth" if share["pair"] <= NARROW else "carry a little of the breadth"),
              h["pair"], share["pair"], mid["pair"], share["cell"], share["whole"],
              middle(REFERENCE["five"]) / REFERENCE["home"], BROAD, NARROW))
    gap = mid["pair"] - mid["cell"]
    print("  F: the net frozen under the small reader answers the questions of other people %s the device (%+.1f "
          "points of the exact match in the middle of the five sets: %.1f %% against %.1f %%; the threshold is "
          "%.1f)" % ("more often than" if gap >= SAME else ("less often than" if gap <= -SAME else "as often as"),
                     gap, mid["pair"], mid["cell"], SAME))
    gap = mid["pair"] - mid["whole"]
    print("  Z: to freeze the net %s (%+.1f points in the middle of the five sets against the same net taught "
          "whole: %.1f %% against %.1f %%; the device has %.1f %%; within %.1f points is to cost no breadth, at the "
          "device or below is to cost all the net had above the device)" % (
              "costs no breadth" if gap >= -SAME else (
                  "costs all the breadth the net had above the device" if mid["pair"] <= mid["cell"]
                  else "costs a part of the breadth"), gap, mid["pair"], mid["whole"], mid["cell"], SAME))
    gap = h["pair"] - h["cell"]
    print("  H: at home the pair answers %s the device (%+.1f points: %.1f %% against %.1f %% on the test half of "
          "the questions of SQuAD alone under their pages; the same net taught whole has %.1f %%; the threshold "
          "is %.1f)" % ("more often than" if gap >= SAME else ("less often than" if gap <= -SAME else "as often as"),
                        gap, h["pair"], h["cell"], h["whole"], SAME))
    print("  for reading: a set by a set, the pair against the device: %s; against the same net taught whole: %s" % (
        ", ".join("%s %+.1f" % (NAME[s], f["pair"][i] - f["cell"][i]) for i, s in enumerate(FIVE)),
        ", ".join("%s %+.1f" % (NAME[s], f["pair"][i] - f["whole"][i]) for i, s in enumerate(FIVE))))
    if "small" in mid and h.get("small") is not None and weights:
        steps = math.log2(weights / TINY)
        print("  for reading: from BERT-tiny to this net under the same reader (%.2f doublings of the weights): the "
              "middle of the five sets %.1f %% -> %.1f %%, %+.2f points a doubling; at home %.1f %% -> %.1f %%, "
              "%+.2f a doubling; what is kept %.2f -> %.2f" % (
                  steps, mid["small"], mid["pair"], (mid["pair"] - mid["small"]) / steps, h["small"], h["pair"],
                  (h["pair"] - h["small"]) / steps, share["small"], share["pair"]))


if __name__ == "__main__":
    main()
