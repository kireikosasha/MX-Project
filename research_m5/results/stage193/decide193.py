"""Stage 193: the search by pieces of words -- the rules of README.

    python decide193.py --seek data/seek.json --probes data/seek-probes.jsonl \
        --answers data/answers/blind.seek.jsonl --reference data/gpt176.seek.jsonl \
        --base ../stage177/data/answers/blind.sole.jsonl \
        --base-reference ../stage176/data/gpt176.sole.jsonl --own ../stage177/data/answers/blind.alone.jsonl \
        --gold ../stage175/data/gold.json

--answers is what the device without the pointers gives on seek8 (every question alone under the page the new search
finds first), --reference what GPT-2 small writes there by itself (the test half), --base and --base-reference what
both gave on sole8 (the page found by the words alone, stage 156), --own what the device gave on alone8 (the question
alone under its own paragraph).  The answers are scored as SQuAD scores them (span175.scores_of).  --trial: only the
dev half, no rule is read.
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

LIFTS, NOTHING, SAME = 3.0, 1.0, 3.0
DEVICE, REFERENCE = 1364441 + 340722, 124439808


def pct(v):
    return 100.0 * float(np.mean(v)) if len(v) else float("nan")


def chance(a, b):
    """How often a split at least as uneven as a against b comes by chance when both sides are equally likely."""
    n, k = a + b, min(a, b)
    if n == 0:
        return 1.0
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n)


def answers(path, part):
    out = {}
    with open(path) as fh:
        for r in map(json.loads, fh):
            if r["part"] != part:
                continue
            assert r["uuid"] not in out, r["uuid"]
            out[str(r["uuid"])] = str(r["answer"])
    return out


def marks(said, gold, keys):
    """(the exact match, F1) of every answer, in the order of the keys."""
    m = np.array([scores_of(said[k], gold[k]) for k in keys], dtype=np.float64).reshape(-1, 2)
    return m[:, 0], m[:, 1]


def pair(name, a, b, left, right):
    both, only_a, only_b = int((a * b).sum()), int((a * (1 - b)).sum()), int(((1 - a) * b).sum())
    return "%s: both right %d, only %s %d, only %s %d, neither %d (such a split by chance: %.3f)" % (
        name, both, left, only_a, right, only_b, len(a) - both - only_a - only_b, chance(only_a, only_b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seek", required=True)
    ap.add_argument("--probes", required=True)
    ap.add_argument("--answers", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--base-reference", required=True)
    ap.add_argument("--own", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--trial", action="store_true")
    args = ap.parse_args()
    with open(args.seek) as fh:
        seek = json.load(fh)
    with open(args.gold) as fh:
        gold = json.load(fh)
    with open(args.probes) as fh:
        probes = {str(p["uuid"]): p for p in map(json.loads, fh)}
    print("Stage 193: the search by pieces of words -- a question finds its page among the %d paragraphs of SQuAD by "
          "BM25 over the words, the pieces of %d signs of the words (x %.2f) and the pairs of words (x %.2f), no "
          "weights; the device is the frozen cell and the third reader that gets nothing of the two readings (%d "
          "weights), the reference is GPT-2 small that writes by itself (%d weights)" % (
              seek["pages"], seek["piece"], seek["pieces"], seek["pairs"], DEVICE, REFERENCE))
    print()
    print("  the check -- the search over the words alone finds the page of sole8 for %d of %d questions" % (
        seek["agree"], seek["questions"]))
    kept = {}
    for part in (("dev",) if args.trial else ("dev", "test")):
        print()
        print("  the %s half (%d questions):" % (part, seek["laws"]["words"][part]["questions"]))
        for law, what in (("words", "the words alone (sole8)"), ("seek", "the words, the pieces and the pairs")):
            f = seek["laws"][law][part]
            print("    the search by %s: the paragraph of the question is the first found for %5.1f %%, among the "
                  "first three for %5.1f %%, ten for %5.1f %%; the answer stands in the first page for %5.1f %%, in "
                  "one of three for %5.1f %%" % (what, f["first"], f["three"], f["ten"], f["inside"], f["inside3"]))
        said = dict(base=answers(args.base, part), seek=answers(args.answers, part), own=answers(args.own, part))
        keys = sorted(said["base"])
        assert sorted(said["seek"]) == keys, "blind has not answered the questions of sole8 on seek8"
        assert sorted(said["own"]) == keys and all(probes[k]["part"] == part for k in keys)
        em, f1 = {}, {}
        for name in said:
            em[name], f1[name] = marks(said[name], gold, keys)
        print("    the device, the exact match / F1 against every answer people gave, per cent: the words alone %.1f "
              "/ %.1f, the new search %.1f / %.1f (%+.1f points of the exact match); under its own paragraph %.1f / "
              "%.1f" % (pct(em["base"]), pct(f1["base"]), pct(em["seek"]), pct(f1["seek"]),
                        pct(em["seek"]) - pct(em["base"]), pct(em["own"]), pct(f1["own"])))
        same = np.array([probes[k]["same"] for k in keys])
        home = np.array([probes[k]["found"] for k in keys]) & ~same
        other = ~same & ~home
        inside = np.array([probes[k]["inside"] for k in keys])
        print("    the page is the page of sole8 for %d questions (the device is right at %.1f %% of them on sole8 "
              "and at %.1f %% here); the new page is the paragraph of the question for %d (right at %.1f %% of them "
              "on sole8, at %.1f %% here, at %.1f %% alone under that paragraph in alone8); another new page for %d "
              "(right at %.1f %% on sole8 and at %.1f %% here; the answer stands in the new page for %d)" % (
                  int(same.sum()), pct(em["base"][same]), pct(em["seek"][same]), int(home.sum()),
                  pct(em["base"][home]), pct(em["seek"][home]), pct(em["own"][home]), int(other.sum()),
                  pct(em["base"][other]), pct(em["seek"][other]), int((other & inside).sum())))
        print("    where the answer stands in the page found: the device is right at %.1f %% of %d questions; where "
              "it does not: at %.1f %% of %d" % (pct(em["seek"][inside]), int(inside.sum()), pct(em["seek"][~inside]),
                                                 int((~inside).sum())))
        print("    " + pair("the device, the words alone and the new search", em["base"], em["seek"], "the words",
                            "the new search"))
        kept[part] = dict(em=em, f1=f1, keys=keys)

    if args.trial:
        print()
        print("  a trial: no rule is read, the search has not said the test half and the device has not read it")
        return
    part = "test"
    em, f1, keys = kept[part]["em"], kept[part]["f1"], kept[part]["keys"]
    ref = dict(base=answers(args.base_reference, part), seek=answers(args.reference, part))
    assert sorted(ref["base"]) == keys and sorted(ref["seek"]) == keys, "the reference has not answered the test half"
    rem, rf1 = {}, {}
    for name in ref:
        rem[name], rf1[name] = marks(ref[name], gold, keys)
    print()
    print("  the reference on the test half, the exact match / F1: the words alone %.1f / %.1f, the new search %.1f "
          "/ %.1f (%+.1f points of the exact match)" % (pct(rem["base"]), pct(rf1["base"]), pct(rem["seek"]),
                                                      pct(rf1["seek"]), pct(rem["seek"]) - pct(rem["base"])))
    print("  " + pair("the new search, the device and the reference", em["seek"], rem["seek"], "the device",
                      "the reference"))
    print("  " + pair("the reference, the words alone and the new search", rem["base"], rem["seek"], "the words",
                      "the new search"))

    gain = pct(em["seek"]) - pct(em["base"])
    print()
    if gain >= LIFTS:
        word = "lifts the answers of the device"
    elif gain <= NOTHING:
        word = "does not lift the answers of the device"
    else:
        word = "lifts the answers of the device a little"
    print("  P: the search by pieces of words %s (%.1f %% of the answers against %.1f %% with the words alone, %+.1f "
          "points of the exact match; %.1f points and more lifts, up to %.1f does not)" % (
              word, pct(em["seek"]), pct(em["base"]), gain, LIFTS, NOTHING))
    d = pct(em["seek"]) - pct(rem["seek"])
    print("  Q: on the pages of the new search the device gives the answer %s the reference (%.1f %% against %.1f "
          "%%, %+.1f points; the threshold is %.1f)" % (
              "more often than" if d >= SAME else "less often than" if d <= -SAME else "as often as",
              pct(em["seek"]), pct(rem["seek"]), d, SAME))
    w, s = seek["laws"]["words"][part], seek["laws"]["seek"][part]
    print("  for reading: the paragraph of the question is the first found for %.1f %% against %.1f %% (%+.1f "
          "points), the answer stands in the first page for %.1f %% against %.1f %% (%+.1f); of a point of pages "
          "with the answer the device makes %.2f of a point of the exact match; the gap to its own paragraph is "
          "%.1f points "
          "(%.1f with the words alone)" % (
              s["first"], w["first"], s["first"] - w["first"], s["inside"], w["inside"], s["inside"] - w["inside"],
              gain / (s["inside"] - w["inside"]) if s["inside"] != w["inside"] else float("nan"),
              pct(em["own"]) - pct(em["seek"]), pct(em["own"]) - pct(em["base"])))


if __name__ == "__main__":
    main()
