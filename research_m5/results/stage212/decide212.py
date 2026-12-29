"""Stage 212: the decision.  The ladder of the dictionary: the reader of the device taught as blind was, over states
that no net made (enc208.py), with the vector of a word taken from dictionaries of different libraries:

    letters  no dictionary: the look of a word, its letters, the signs before it (stage 208)
    w090     the vector of a word counted from the first 90 MB of the library (this stage)
    words    counted the same way from the first 900 MB (stage 208)
    glove    GloVe of 100 numbers, made by other people of 6 billion words (this stage)
    cell     the device: the cell dm-256 and blind (stages 177, 188)
    tiny     BERT-tiny frozen under the same reader (stage 205), when its answers are there

Each answers the questions of SQuAD alone under their pages (alone8) and the questions of the five other sets of
stage 188.  An answer is scored by the rules of SQuAD against every answer of the list of its question.

    python decide212.py --answers data/answers --floor ANSWERS208 --wide ANSWERS199 [--small ANSWERS205]
                        --logs logs [--floor-logs LOGS208] --alone-probes alone-probes.jsonl
                        --probes other-probes-1.jsonl other-probes-2.jsonl --gold gold.json --gold-other gold.json
                        [--kinds w090 glove] [--trial]

--answers   the folder with KIND.alone.jsonl, KIND.o1.jsonl, KIND.o2.jsonl (this stage)
--floor     the folder with words.*.jsonl and letters.*.jsonl (stage 208)
--wide      the folder with blind.alone.jsonl, blind.o1.jsonl, blind.o2.jsonl (the device)
--small     the folder with tiny.alone.jsonl, tiny.o1.jsonl, tiny.o2.jsonl (stage 205); left out when not there
--trial     the dev parts only, and of them the questions the first kind has answered; no rule is read
"""
import argparse
import json
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.environ.get("MX_RESULTS") or os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(R, "stage188"))
sys.path.insert(0, os.path.join(R, "stage199"))
from decide188 import SETS, pct, rows, scores_of  # noqa: E402  (it puts stage 175 on the path)
from kinds199 import thing  # noqa: E402

GROWS, FLAT = 2.0, 0.7
FIVE = tuple(short for short, _, _ in SETS)
NAME = {short: name for short, name, _ in SETS}
REFERENCE = dict(home=54.2, five=(57.3, 27.5, 12.2, 33.6, 33.0))  # GPT-2 small taught whole, the test parts
LADDER = ("letters", "w090", "words", "glove")  # the dictionaries, a larger library after a smaller one
OURS = ("w090", "glove")  # the kinds of this stage
LIBRARY = dict(letters="no library", w090="90 MB", words="900 MB", glove="6 billion words, other people")
WHAT = dict(letters="no dictionary: the look of a word, its letters, the signs before it (stage 208)",
            w090="the vector of a word counted from the first 90 MB of the library (this stage)",
            words="the vector of a word counted from the first 900 MB of the library (stage 208)",
            glove="the vector of a word from outside: GloVe, made by other people of 6 billion words (this stage)",
            cell="the device: the cell dm-256 (1 364 441 weights, frozen) and blind",
            tiny="BERT-tiny (4 369 408 weights, frozen) under the same reader (stage 205)")


def chance(a, b):
    """How often a split at least as uneven as a against b comes by chance when both sides are equally likely
    (whole numbers all the way: the split of thousands of questions does not fit a float)."""
    n, k = a + b, min(a, b)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def middle(five):
    return float(np.mean(five))


def lines_of(path, starts):
    if not path or not os.path.exists(path):
        return []
    with open(path) as fh:
        return [line for line in fh.read().split("\n") if line.startswith(starts)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True)
    ap.add_argument("--floor", required=True)
    ap.add_argument("--wide", required=True)
    ap.add_argument("--small", default="")
    ap.add_argument("--logs", default="")
    ap.add_argument("--floor-logs", default="")
    ap.add_argument("--alone-probes", required=True)
    ap.add_argument("--probes", nargs="+", required=True, help="the probes of the two texts of stage 188")
    ap.add_argument("--gold", required=True, help="the answers people gave to the questions of SQuAD (gold175.py)")
    ap.add_argument("--gold-other", required=True, help="the answers of the five sets (text188.py)")
    ap.add_argument("--kinds", nargs="+", default=list(OURS), choices=OURS)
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
    for kind in ("letters", "words"):
        files[kind] = [os.path.join(args.floor, "%s.%s.jsonl" % (kind, t)) for t in texts]
    files["cell"] = [os.path.join(args.wide, "blind.%s.jsonl" % t) for t in texts]
    if args.small:
        small = [os.path.join(args.small, "tiny.%s.jsonl" % t) for t in texts]
        if all(os.path.exists(f) for f in small):
            files["tiny"] = small
    who_all = [who for who in LADDER + ("cell", "tiny") if who in files]
    steps = [who for who in LADDER if who in files]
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

    print("Stage 212: the ladder of the dictionary -- the reader of the device (340 722 weights) taught as blind "
          "was, over states that no net made, with the vector of a word taken from dictionaries of different "
          "libraries")
    print()
    for kind in args.kinds:
        for line in lines_of(os.path.join(args.logs, "teach-%s.log" % kind) if args.logs else "",
                             ("SPAN177 teach on", "epoch ", "SPAN177 teach done")):
            print("  the school of %s: %s" % (kind, line[:260]))
        print()
    for who in who_all:
        print("  %-8s %s" % (who + ":", WHAT[who]))
    print()
    has = {}  # at what part of the places of alone8 a word has a vector of the dictionary
    for who in steps:
        folder = args.logs if who in args.kinds else args.floor_logs
        for line in lines_of(os.path.join(folder, "states-%s-alone.log" % who) if folder else "", ("ENC208 ",)):
            got = re.search(r"has a counted vector at ([0-9.]+) % of the places \(([0-9.]+) % of the different", line)
            if got:
                has[who] = (float(got.group(1)), float(got.group(2)))
    home, five, kind_of, f1 = {}, {}, {}, {}
    for part in parts:
        home[part], five[part], kind_of[part], f1[part] = {}, {}, {}, {}
        print("  the %s part, the exact match (at home also F1); the five other sets; their middle; what is kept "
              "of the home number:" % part)
        print("    %-8s %14s   %s   %6s  %5s" % ("", "at home", "  ".join("%6s" % s for s in FIVE), "middle",
                                                "keeps"))
        for who in who_all:
            got = marks(who, keys_of("alone", part))
            home[part][who] = pct(got[:, 0]) if got is not None else None
            f1[part][who] = pct(got[:, 1]) if got is not None else None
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
                who + ":", "%5.1f / %5.1f" % (home[part][who], f1[part][who]) if got is not None else "%13s" % "-",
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
    for who in steps + ["cell"]:
        assert h[who] is not None and f[who] is not None, "%s has not answered all of the test parts" % who
    mid = {who: middle(f[who]) for who in who_all if f[who] is not None}
    print("  the ladder, the test parts (the library the dictionary is made of; the places of the questions alone "
          "where the word has a vector; at home the exact match and F1; the middle of the five other sets):")
    for who in steps:
        print("    %-8s %-30s %-22s %5.1f / %5.1f   %5.1f" % (
            who + ":", LIBRARY[who], "%.1f %% of the places" % has[who][0] if who in has else (
                "no vector" if who == "letters" else "-"), h[who], f1["test"][who], mid[who]))
    print()
    keys_home = keys_of("alone", "test")
    keys_five = [u for s in FIVE for u in keys_of(s, "test")]
    print("  the pairs of answers, the test parts:")
    pairs = [(steps[i + 1], steps[i]) for i in range(len(steps) - 1)]  # a step of the ladder against the one below
    pairs += [(kind, other) for kind in args.kinds for other in ("letters", "cell") if (kind, other) not in pairs]
    for a, b in pairs:
        print("    at home, %d questions, %s and %s: %s" % (len(keys_home), a, b, split(a, b, keys_home)))
        print("    the five sets, %d questions, %s and %s: %s" % (len(keys_five), a, b, split(a, b, keys_five)))
    print()

    def verdict(gap, grows, little, flat):
        return grows if gap >= GROWS else (flat if gap <= FLAT else little)

    if "w090" in args.kinds:
        gap = h["words"] - h["w090"]
        print("  L: %s (%+.1f points at home from the dictionary of 90 MB to the dictionary of 900 MB: %.1f %% and "
              "%.1f %% on the test half of the questions of SQuAD alone under their pages; with no dictionary "
              "%.1f %%; %.1f and more is to grow, %.1f and less is not to)" % (
                  verdict(gap, "the dictionary grows with the library", "the dictionary grows a little with the "
                          "library", "a tenth of the library is enough for the dictionary"),
                  gap, h["w090"], h["words"], h["letters"], GROWS, FLAT))
    else:
        print("  L is not read: the dictionary of 90 MB is not among the kinds")
    if "glove" in args.kinds:
        gap = h["glove"] - h["words"]
        print("  G: a dictionary of a far larger library %s (%+.1f points at home from the dictionary counted of "
              "900 MB to GloVe of 6 billion words: %.1f %% and %.1f %%; %.1f and more is to read better, %.1f and "
              "less is not to)" % (
                  verdict(gap, "reads better: to count further is worth it", "reads a little better",
                          "does not read better: the dictionary is full"),
                  gap, h["words"], h["glove"], GROWS, FLAT))
    else:
        print("  G is not read: GloVe is not among the kinds")
    print("  for reading: the questions of other people, the middle of the five sets: %s" % "; ".join(
        "%s %.1f %% (%+.1f to the step below)" % (who, mid[who], mid[who] - mid[steps[i - 1]]) if i else
        "%s %.1f %%" % (who, mid[who]) for i, who in enumerate(steps)))
    print("  for reading: what is kept of the home number on the questions of other people: %s; the reference "
          "%.2f" % (", ".join("%s %.2f" % (who, mid[who] / h[who]) for who in who_all if who in mid and h[who]),
                    middle(REFERENCE["five"]) / REFERENCE["home"]))
    for kind in args.kinds:
        print("  for reading: a set by a set, %s against words: %s" % (
            kind, ", ".join("%s %+.1f" % (NAME[s], f[kind][i] - f["words"][i]) for i, s in enumerate(FIVE))))
    print("  for reading: the whole dictionary, from letters to the best step: %+.1f points at home (%s), %+.1f "
          "in the middle of the five sets (%s)" % (
              max(h[w] for w in steps) - h["letters"], max(steps, key=lambda w: h[w]),
              max(mid[w] for w in steps) - mid["letters"], max(steps, key=lambda w: mid[w])))
    if "tiny" in mid and h.get("tiny") is not None:
        print("  for reading: against BERT-tiny frozen under the same reader: at home %s; in the middle of the five "
              "sets %s" % (", ".join("%s %+.1f" % (k, h[k] - h["tiny"]) for k in steps),
                           ", ".join("%s %+.1f" % (k, mid[k] - mid["tiny"]) for k in steps)))


if __name__ == "__main__":
    main()
