"""Stage 185: the library grows -- the rules of README.

    python decide185.py --find data/find.json --probes data --answers data/answers --reference data \
        --base ../stage177/data/answers/blind.sole.jsonl --base-reference ../stage176/data/gpt176.sole.jsonl \
        --gold ../stage175/data/gold.json

--probes is the folder with mid-probes.jsonl and wide-probes.jsonl, --answers the folder with blind.mid.jsonl and
blind.wide.jsonl (the device without the pointers), --reference the folder with gpt176.wide.jsonl (GPT-2 small that
writes by itself, the test half), --base and --base-reference what both gave on sole8 (the library of the paragraphs
of SQuAD alone).  The answers are scored as SQuAD scores them (span175.scores_of).  --trial: only the dev half, no
rule is read.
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

LITTLE, MUCH, SAME = 3.0, 10.0, 3.0
DEVICE, REFERENCE = 1364441 + 340722, 124439808
NAMES = (("base", "the paragraphs of SQuAD alone (sole8)"), ("mid", "and every tenth paragraph of enwik9"),
         ("wide", "and every paragraph of enwik9"))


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
    ap.add_argument("--find", required=True)
    ap.add_argument("--probes", required=True)
    ap.add_argument("--answers", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--base-reference", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--trial", action="store_true")
    args = ap.parse_args()
    with open(args.find) as fh:
        find = json.load(fh)
    with open(args.gold) as fh:
        gold = json.load(fh)
    probes = {}
    for name in ("mid", "wide"):
        with open(os.path.join(args.probes, name + "-probes.jsonl")) as fh:
            probes[name] = {str(p["uuid"]): p for p in map(json.loads, fh)}
    pages = {name: find["levels"][name]["pages"] for name, _ in NAMES}
    print("Stage 185: the library grows -- the paragraphs of enwik9 join the %d paragraphs of SQuAD a question looks "
          "for its page among; the device is the frozen cell and the third reader that gets nothing of the two "
          "readings (%d weights), the reference is GPT-2 small that writes by itself (%d weights)" % (
              find["squad"], DEVICE, REFERENCE))
    print()
    print("  the search (BM25 over words, no weights): %d paragraphs of enwik9; the check -- the search made again "
          "finds the page of sole8 for %d questions" % (find["enwik9"], find["agree"]))
    kept = {}
    for part in (("dev",) if args.trial else ("dev", "test")):
        print()
        print("  the %s half (%d questions):" % (part, find["levels"]["base"][part]["questions"]))
        for name, what in NAMES:
            f = find["levels"][name][part]
            print("    %-4s %8d pages (%s): the paragraph of the question is the first found for %5.1f %%, among the "
                  "first three for %5.1f %%; the answer stands in the first page for %5.1f %%; the first page is a "
                  "paragraph of enwik9 for %5.1f %%" % (name, pages[name], what, f["first"], f["three"], f["inside"],
                                                         f["enwik"]))
        said = {"base": answers(args.base, part)}
        for name in ("mid", "wide"):
            said[name] = answers(os.path.join(args.answers, "blind.%s.jsonl" % name), part)
        keys = sorted(said["base"])
        for name in ("mid", "wide"):
            assert sorted(said[name]) == keys, "blind has not answered the questions of sole8 on %s" % name
            assert all(probes[name][k]["part"] == part for k in keys)
        em, f1 = {}, {}
        for name, _ in NAMES:
            em[name], f1[name] = marks(said[name], gold, keys)
        print("    the device, the exact match / F1 against every answer people gave, per cent: " + ", ".join(
            "%s %.1f / %.1f" % (name, pct(em[name]), pct(f1[name])) for name, _ in NAMES))
        for name in ("mid", "wide"):
            same = np.array([probes[name][k]["same"] for k in keys])
            enwik = np.array([probes[name][k]["source"] == "enwik9" for k in keys])
            inside = np.array([probes[name][k]["inside"] for k in keys])
            new = ~same
            print("    %s: the page is the page of sole8 for %d questions (the device is right at %.1f %% of them on "
                  "sole8 and at %.1f %% here); the page is another one for %d (right at %.1f %% of them on sole8 and "
                  "at %.1f %% here; the new page is a paragraph of enwik9 for %d, the answer stands in the new page "
                  "as it is written for %d, the device is right on a paragraph of enwik9 at %d)" % (
                      name, int(same.sum()), pct(em["base"][same]), pct(em[name][same]), int(new.sum()),
                      pct(em["base"][new]), pct(em[name][new]), int((new & enwik).sum()), int((new & inside).sum()),
                      int(em[name][new & enwik].sum())))
            print("    " + pair("the device, base and %s" % name, em["base"], em[name], "base", name))
        kept[part] = dict(em=em, f1=f1, keys=keys)

    if args.trial:
        print()
        print("  a trial: no rule is read, the device has not read the test half")
        return
    part = "test"
    em, f1, keys = kept[part]["em"], kept[part]["f1"], kept[part]["keys"]
    ref = {"base": answers(args.base_reference, part),
           "wide": answers(os.path.join(args.reference, "gpt176.wide.jsonl"), part)}
    assert sorted(ref["base"]) == keys and sorted(ref["wide"]) == keys, "the reference has not answered the test half"
    rem, rf1 = {}, {}
    for name in ("base", "wide"):
        rem[name], rf1[name] = marks(ref[name], gold, keys)
    print()
    print("  the reference on the test half, the exact match / F1: base %.1f / %.1f, wide %.1f / %.1f" % (
        pct(rem["base"]), pct(rf1["base"]), pct(rem["wide"]), pct(rf1["wide"])))
    print("  " + pair("wide, the device and the reference", em["wide"], rem["wide"], "the device", "the reference"))
    print("  " + pair("the reference, base and wide", rem["base"], rem["wide"], "base", "wide"))

    times = pages["wide"] / pages["base"]
    loss = pct(em["base"]) - pct(em["wide"])
    print()
    if loss <= LITTLE:
        print("  G: a library %.0f times larger costs the device almost nothing (%.1f %% of the answers against "
              "%.1f %%, %+.1f points; up to %.1f points is almost nothing)" % (
                  times, pct(em["wide"]), pct(em["base"]), -loss, LITTLE))
    elif loss >= MUCH:
        print("  G: a library %.0f times larger takes the answers of the device down (%.1f %% against %.1f %%, "
              "%+.1f points; %.1f points and more is down)" % (times, pct(em["wide"]), pct(em["base"]), -loss, MUCH))
    else:
        print("  G: a library %.0f times larger costs the device a part of its answers (%.1f %% against %.1f %%, "
              "%+.1f points; up to %.1f points is almost nothing, %.1f and more is down)" % (
                  times, pct(em["wide"]), pct(em["base"]), -loss, LITTLE, MUCH))
    d = pct(em["wide"]) - pct(rem["wide"])
    print("  W: on the pages of the largest library the device gives the answer %s the reference (%.1f %% against "
          "%.1f %%, %+.1f points; the threshold is %.1f)" % (
              "more often than" if d >= SAME else "less often than" if d <= -SAME else "as often as",
              pct(em["wide"]), pct(rem["wide"]), d, SAME))
    first = {name: find["levels"][name][part]["first"] for name, _ in NAMES}
    print("  for reading: the paragraph of the question is the first found for %.1f, %.1f and %.1f %% (base, mid, "
          "wide); the device answers %.1f, %.1f and %.1f %%; a tenfold of pages costs the search %.1f points and the "
          "device %.1f points of the exact match (between base and wide); the reference loses %.1f points between "
          "base and wide" % (
              first["base"], first["mid"], first["wide"], pct(em["base"]), pct(em["mid"]), pct(em["wide"]),
              (first["base"] - first["wide"]) / math.log10(times), loss / math.log10(times),
              pct(rem["base"]) - pct(rem["wide"])))


if __name__ == "__main__":
    main()
