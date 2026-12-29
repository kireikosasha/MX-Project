"""Stage 209: the decision.  A cell that reads words -- a small net of our own over the counted dictionary
(cell209.py) -- under the reader of the device taught as blind was, next to the same reader over other states:

    mix      the counted vector of a word and its look (stage 208) with the net in the place of the letters
    net      the net alone: 108 numbers of each half
    words    no net: the counted vector of a word, its look, its letters (stage 208), when its answers are there
    cell     the device: the cell dm-256 that reads bytes, and blind (stages 177, 188)
    tiny     BERT-tiny frozen under the same reader (stage 205), when its answers are there
    mini     BERT-mini frozen under the same reader (stage 207), when its answers are there

Each answers the questions of SQuAD alone under their pages (alone8) and the questions of the five other sets of
stage 188.  An answer is scored by the rules of SQuAD against every answer of the list of its question.

    python decide209.py --answers data/answers --wide ANSWERS199 [--floor ANSWERS208] [--small ANSWERS205]
                        [--mini ANSWERS207] --logs logs --alone-probes alone-probes.jsonl
                        --probes other-probes-1.jsonl other-probes-2.jsonl --gold gold.json --gold-other gold.json
                        [--kinds mix net] [--trial]

--answers   the folder with KIND.alone.jsonl, KIND.o1.jsonl, KIND.o2.jsonl (this stage)
--wide      the folder with blind.alone.jsonl, blind.o1.jsonl, blind.o2.jsonl (the device)
--floor     the folder with words.alone.jsonl, words.o1.jsonl, words.o2.jsonl (stage 208); left out when not there
--small     the folder with tiny.alone.jsonl, tiny.o1.jsonl, tiny.o2.jsonl (stage 205); left out when not there
--mini      the folder with reader.alone.jsonl, reader.o1.jsonl, reader.o2.jsonl (stage 207); left out when not there
--trial     the dev parts only, and of them the questions the first kind has answered; no rule is read
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.environ.get("MX_RESULTS") or os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(R, "stage188"))
sys.path.insert(0, os.path.join(R, "stage199"))
from decide188 import SETS, pct, rows, scores_of  # noqa: E402  (it puts stage 175 on the path)
from kinds199 import thing  # noqa: E402

BROAD, NARROW, SAME, LITTLE = 0.55, 0.47, 3.0, 1.0
FIVE = tuple(short for short, _, _ in SETS)
NAME = {short: name for short, name, _ in SETS}
REFERENCE = dict(home=54.2, five=(57.3, 27.5, 12.2, 33.6, 33.0))  # GPT-2 small taught whole, the test parts
WHAT = dict(mix="the cell of words beside the dictionary: the counted vector of a word, its look, 52 numbers of each "
                "half of the net, the signs (this stage)",
            net="the cell of words alone: 108 numbers of each half of the net, the signs (this stage)",
            one="the left half of the cell of words alone: 108 numbers, the signs (this stage)",
            words="no net: the counted vector of a word, its look, its letters, the signs (stage 208)",
            cell="the device: the cell dm-256 that reads bytes (1 364 441 weights, frozen) and blind",
            tiny="BERT-tiny (4 369 408 weights, frozen) under the same reader (stage 205)",
            mini="BERT-mini (11 104 768 weights, frozen) under the same reader (stage 207)")
OTHERS = ("words", "cell", "tiny", "mini")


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
    ap.add_argument("--answers", required=True)
    ap.add_argument("--wide", required=True)
    ap.add_argument("--floor", default="")
    ap.add_argument("--small", default="")
    ap.add_argument("--mini", default="")
    ap.add_argument("--logs", default="")
    ap.add_argument("--alone-probes", required=True)
    ap.add_argument("--probes", nargs="+", required=True, help="the probes of the two texts of stage 188")
    ap.add_argument("--gold", required=True, help="the answers people gave to the questions of SQuAD (gold175.py)")
    ap.add_argument("--gold-other", required=True, help="the answers of the five sets (text188.py)")
    ap.add_argument("--kinds", nargs="+", default=["mix", "net"])
    ap.add_argument("--trial", action="store_true")
    args = ap.parse_args()
    with open(args.gold) as fh:
        gold = json.load(fh)
    with open(args.gold_other) as fh:
        gold.update(json.load(fh))
    probes = {}
    for f in args.probes:
        for p in rows(f):
            assert p["uuid"] not in probes
            probes[p["uuid"]] = p
    for p in rows(args.alone_probes):
        assert p["uuid"] not in probes
        probes[p["uuid"]] = dict(p, cond="alone")
    texts = ("alone", "o1", "o2")
    files = {kind: [os.path.join(args.answers, "%s.%s.jsonl" % (kind, t)) for t in texts] for kind in args.kinds}
    files["cell"] = [os.path.join(args.wide, "blind.%s.jsonl" % t) for t in texts]
    for who, folder, name in (("words", args.floor, "words"), ("tiny", args.small, "tiny"),
                              ("mini", args.mini, "reader")):
        if folder:
            there = [os.path.join(folder, "%s.%s.jsonl" % (name, t)) for t in texts]
            if all(os.path.exists(f) for f in there):
                files[who] = there
    who_all = [who for who in list(args.kinds) + list(OTHERS) if who in files]
    first = args.kinds[0]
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
            keys = [u for u in keys if u in said[first]]
        return keys

    def marks(who, keys):
        if not keys or not all(u in said[who] for u in keys):
            return None
        return np.array([scores_of(said[who][u]["answer"], gold[u]) for u in keys]).reshape(-1, 2)

    def split(a, b, keys):
        x, y = marks(a, keys)[:, 0], marks(b, keys)[:, 0]
        only, lost = int((x * (1 - y)).sum()), int(((1 - x) * y).sum())
        return "both right %d, only %s %d, only %s %d (such a split by chance: %.3f)" % (
            int((x * y).sum()), a, only, b, lost, chance(only, lost))

    print("Stage 209: a cell that reads words -- a small net of our own over the counted dictionary, taught on plain "
          "text to tell the next word -- under the reader of the device (340 722 weights) taught as blind was")
    print()
    log = os.path.join(args.logs, "teach-cell.log") if args.logs else ""
    if log and os.path.exists(log):
        with open(log) as fh:
            for line in fh.read().split("\n"):
                if line.startswith(("CELL209 ", "from left to right, ", "from right to left, ")):
                    print("  the cell of words: %s" % line[:330])
        print()
    for kind in args.kinds:
        log = os.path.join(args.logs, "teach-%s.log" % kind) if args.logs else ""
        if log and os.path.exists(log):
            with open(log) as fh:
                for line in fh.read().split("\n"):
                    if line.startswith(("SPAN177 teach on", "epoch ", "SPAN177 teach done")):
                        print("  the school of %s: %s" % (kind, line[:260]))
            print()
    for who in who_all:
        print("  %-8s %s" % (who + ":", WHAT[who]))
    print()
    home, five, kind_of = {}, {}, {}
    for part in parts:
        home[part], five[part], kind_of[part] = {}, {}, {}
        print("  the %s part, the exact match (at home also F1); the five other sets; their middle; what is kept "
              "of the home number:" % part)
        print("    %-8s %14s   %s   %6s  %5s" % ("", "at home", "  ".join("%6s" % s for s in FIVE), "middle",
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
            kind_of[part][who] = kinds
            mid = middle(vals) if vals else float("nan")
            print("    %-8s %s   %s   %6.1f%s %5s" % (
                who + ":", "%5.1f / %5.1f" % (home[part][who], pct(got[:, 1])) if got is not None else "%13s" % "-",
                "  ".join(line), mid, " " if whole_set else "*",
                "%.2f" % (mid / home[part][who]) if home[part][who] else "-"))
        if part == "test":
            print("    %-8s %5.1f           %s   %6.1f  %5.2f   GPT-2 small taught whole in the same school, it "
                  "writes its answer (stages 165, 188)" % (
                      "", REFERENCE["home"], "  ".join("%6.1f" % v for v in REFERENCE["five"]),
                      middle(REFERENCE["five"]), middle(REFERENCE["five"]) / REFERENCE["home"]))
        print("    the answer is a thing of the kind of the answer people gave (a number, a name, a common word), "
              "per cent of the questions: %s" % "; ".join("%s: %s" % (NAME[s], ", ".join(
                  "%s %.1f" % (who, kind_of[part][who][s]) for who in who_all if s in kind_of[part][who]))
                  for s in FIVE))
        print()
    if args.trial:
        print("  a trial: the dev parts only, and of them the questions %s has answered (* the middle of the sets "
              "that have questions there); no rule is read" % first)
        return
    h, f = home["test"], five["test"]
    for who in list(args.kinds) + ["cell"]:
        assert h[who] is not None and f[who] is not None, "%s has not answered all of the test parts" % who
    mid = {who: middle(f[who]) for who in who_all if f[who] is not None and h[who] is not None}
    share = {who: mid[who] / h[who] for who in mid if h[who]}
    keys_home = keys_of("alone", "test")
    keys_five = [u for s in FIVE for u in keys_of(s, "test")]
    print("  the pairs of answers, the test parts:")
    pairs = [(kind, other) for kind in args.kinds for other in OTHERS if other in mid]
    pairs += [(a, b) for i, a in enumerate(args.kinds) for b in args.kinds[i + 1:]]
    for a, b in pairs:
        print("    at home, %d questions, %s and %s: %s" % (len(keys_home), a, b, split(a, b, keys_home)))
        print("    the five sets, %d questions, %s and %s: %s" % (len(keys_five), a, b, split(a, b, keys_five)))
    print()
    if "mix" in args.kinds and "words" in mid:
        gap = h["mix"] - h["words"]
        print("  P: over the dictionary the reader %s (%+.1f points at home: %.1f %% with the cell of words in the "
              "place of the letters, %.1f %% with no net, on the test half of the questions of SQuAD alone under "
              "their pages; %.1f and more is to need it, %.1f and less is not to)" % (
                  "needs a net of our own that reads" if gap >= SAME else (
                      "needs no net that reads" if gap <= LITTLE else "needs a net of our own that reads a little"),
                  gap, h["mix"], h["words"], SAME, LITTLE))
    else:
        print("  P: not read (%s)" % ("the kind mix is not among the kinds" if "mix" not in args.kinds
                                     else "the answers of stage 208 are not there"))
    if "net" in args.kinds:
        gap = h["net"] - h["cell"]
        print("  W: at home the cell of words under the reader answers %s the cell of bytes (%+.1f points: %.1f %% "
              "against %.1f %%; the threshold is %.1f)" % (
                  "more often than" if gap >= SAME else ("less often than" if gap <= -SAME else "as often as"),
                  gap, h["net"], h["cell"], SAME))
    else:
        print("  W: not read (the kind net is not among the kinds)")
    lead = "mix" if "mix" in args.kinds else first
    gap = mid[lead] - mid["cell"]
    print("  F: with the cell of words (%s) the reader answers the questions of other people %s the device (%+.1f "
          "points of the exact match in the middle of the five sets: %.1f %% against %.1f %%; the threshold is "
          "%.1f)" % (lead, "more often than" if gap >= SAME else ("less often than" if gap <= -SAME
                                                                 else "as often as"),
                     gap, mid[lead], mid["cell"], SAME))
    print("  D: the states of the cell of words (%s) %s (of its %.1f %% at home the reader over them keeps %.2f on "
          "the questions of other people; the device keeps %.2f%s, the reference %.2f; %.2f and more is to carry "
          "the breadth, %.2f and less is not to)" % (
              lead, "carry the breadth" if share[lead] >= BROAD else (
                  "do not carry the breadth" if share[lead] <= NARROW else "carry a little of the breadth"),
              h[lead], share[lead], share["cell"],
              "".join(", %s %.2f" % (who, share[who]) for who in ("words", "tiny", "mini") if who in share),
              middle(REFERENCE["five"]) / REFERENCE["home"], BROAD, NARROW))
    for kind in args.kinds:
        print("  for reading: %s, the middle of the five sets %.1f %% (%+.1f against the device), it keeps %.2f; a "
              "set by a set against the device: %s" % (
                  kind, mid[kind], mid[kind] - mid["cell"], share[kind],
                  ", ".join("%s %+.1f" % (NAME[s], f[kind][i] - f["cell"][i]) for i, s in enumerate(FIVE))))
    for other in ("words", "tiny", "mini"):
        if other in mid:
            print("  for reading: against %s: at home %s; in the middle of the five sets %s" % (
                other, ", ".join("%s %+.1f" % (k, h[k] - h[other]) for k in args.kinds),
                ", ".join("%s %+.1f" % (k, mid[k] - mid[other]) for k in args.kinds)))


if __name__ == "__main__":
    main()
