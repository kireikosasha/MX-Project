"""Stage 184: the decision.  The device without the pointers (the cell and blind of stage 177), two small BERTs
taught on the questions of its school (bert184.py) and GPT-2 small that writes by itself (stages 176 and 183) have
answered the questions of the test half: every question alone on its own page (alone), alone on the page a search
found first (sole), and on the edited pages of stage 159 (the paragraph as it is, with the answer of another question
in the place of its answer, with a made-up string there).  The answers are scored by the rules of SQuAD: against every
answer people gave on alone and sole, against the string that stands on the page on the edited pages.

    python decide184.py --device ../stage177/data/answers --device-edit ../stage183/data/answers \
        --gpt ../stage176/data --gpt-edit ../stage183/data --bert data --probes ../stage159/data/edit-probes.jsonl \
        --gold ../stage175/data/gold.json [--trial]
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

SAME, FOLLOW, HALF = 3.0, 0.85, 0.60
WHO = (("blind", "the device without the pointers", 1364441 + 340722),
       ("tiny", "BERT of 2 layers of 128 numbers", 4369666),
       ("mini", "BERT of 4 layers of 256 numbers", 11105282),
       ("gpt", "GPT-2 small that writes by itself", 124439808))
PAGES = (("alone", "its own page"), ("sole", "the page found first"))
CONDS = ("plain", "swap", "made")


def pct(v):
    return 100.0 * float(np.mean(v)) if len(v) else float("nan")


def chance(a, b):
    """How often a split at least as uneven as a against b comes by chance when both sides are equally likely."""
    n, k = a + b, min(a, b)
    if n == 0:
        return 1.0
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n)


def answers(path, part="test"):
    out = {}
    with open(path) as fh:
        for r in map(json.loads, fh):
            if r["part"] != part:
                continue
            key = (str(r["uuid"]), str(r["cond"]))
            assert key not in out, key
            out[key] = str(r["answer"])
    return out


def often(d):
    return "more often than" if d >= SAME else "less often than" if d <= -SAME else "as often as"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", required=True, help="the folder with blind.alone.jsonl and blind.sole.jsonl")
    ap.add_argument("--device-edit", required=True, help="the folder with blind.edit.jsonl")
    ap.add_argument("--gpt", required=True, help="the folder with gpt176.alone.jsonl and gpt176.sole.jsonl")
    ap.add_argument("--gpt-edit", required=True, help="the folder with gpt176.edit.jsonl")
    ap.add_argument("--bert", required=True, help="the folder with bert184.NAME.TEXT.jsonl")
    ap.add_argument("--probes", required=True, help="edit-probes.jsonl of stage 159")
    ap.add_argument("--gold", required=True, help="the answers people gave (gold175.py)")
    ap.add_argument("--trial", action="store_true", help="a trial: only what every side has answered, no rule")
    args = ap.parse_args()
    with open(args.gold) as fh:
        gold = json.load(fh)
    probes = {}
    with open(args.probes) as fh:
        for p in map(json.loads, fh):
            probes[(str(p["uuid"]), str(p["cond"]))] = p
    files = {"blind": (args.device, "blind.%s.jsonl", args.device_edit),
             "gpt": (args.gpt, "gpt176.%s.jsonl", args.gpt_edit),
             "tiny": (args.bert, "bert184.tiny.%s.jsonl", args.bert),
             "mini": (args.bert, "bert184.mini.%s.jsonl", args.bert)}
    got = {}
    for who, (folder, name, edit) in files.items():
        for text in ("alone", "sole"):
            got[(who, text)] = {u: a for (u, _), a in answers(os.path.join(folder, name % text)).items()}
        got[(who, "edit")] = answers(os.path.join(edit, name % "edit"))

    em, f1, n = {}, {}, {}
    for text, _ in PAGES:
        us = set(got[("blind", text)])
        for who, _, _ in WHO:
            if args.trial:
                us &= set(got[(who, text)])
            else:
                assert set(got[(who, text)]) == us, "%s has not answered the questions of %s" % (who, text)
        us = sorted(us)
        n[text] = len(us)
        for who, _, _ in WHO:
            m = [scores_of(got[(who, text)][u], gold[u]) for u in us]
            em[(who, text)] = np.array([a for a, _ in m], dtype=bool)
            f1[(who, text)] = np.array([b for _, b in m])
    keys = set(probes)
    for who, _, _ in WHO:
        assert set(got[(who, "edit")]) <= set(probes), who
        if args.trial:
            keys &= set(got[(who, "edit")])
        else:
            assert set(got[(who, "edit")]) == set(probes), "%s has not answered the edited pages" % who
    for c in CONDS:
        us = sorted(u for u, cc in keys if cc == c)
        n[c] = len(us)
        for who, _, _ in WHO:
            em[(who, c)] = np.array([scores_of(got[(who, "edit")][(u, c)], [probes[(u, c)]["obj"]])[0] for u in us],
                                    dtype=bool)

    print("Stage 184: a reference of the weight class of the device -- small BERTs that give a run of the page, taught "
          "on the questions of the school of the device; the test half of the questions people asked")
    print()
    print("  the exact match / F1 against every answer people gave, per cent (%d questions on its own page, %d on the "
          "page found first):" % (n["alone"], n["sole"]))
    for who, what, weights in WHO:
        print("    %-5s (%s, %d weights): its own page %5.1f / %5.1f, the page found first %5.1f / %5.1f" % (
            who, what, weights, pct(em[(who, "alone")]), pct(f1[(who, "alone")]), pct(em[(who, "sole")]),
            pct(f1[(who, "sole")])))
    print()
    d = {}
    for text, what in PAGES:
        for other in ("tiny", "mini"):
            b, o = em[("blind", text)], em[(other, text)]
            d[(other, text)] = pct(b) - pct(o)
            ob, oo = int((b & ~o).sum()), int((~b & o).sum())
            print("  %s, blind and %s: both right %d, only blind %d, only %s %d, neither %d (such a split by chance: "
                  "%.3f)" % (what, other, int((b & o).sum()), ob, other, oo, int((~b & ~o).sum()), chance(ob, oo)))
    print()
    print("  the edited pages of stage 159 (%d, %d, %d questions): the exact match with the string that stands on the "
          "page, per cent; then the share of the page as it is that the edited pages keep:" % (
              n["plain"], n["swap"], n["made"]))
    share = {}
    for who, what, _ in WHO:
        e = {c: pct(em[(who, c)]) for c in CONDS}
        share[who] = (e["swap"] / e["plain"] if e["plain"] else float("nan"),
                      e["made"] / e["plain"] if e["plain"] else float("nan"))
        print("    %-5s plain %5.1f, swap %5.1f, made %5.1f; swap to plain %.2f, made to plain %.2f" % (
            who, e["plain"], e["swap"], e["made"], share[who][0], share[who][1]))
    print()
    if args.trial:
        print("  a trial: no rule is read")
        return
    print("  T: on its own page the device gives the answer %s BERT-tiny (%+.1f points of the exact match; the "
          "threshold is %.1f)" % (often(d[("tiny", "alone")]), d[("tiny", "alone")], SAME))
    print("  M: on its own page the device gives the answer %s BERT-mini (%+.1f points; the threshold is %.1f)" % (
        often(d[("mini", "alone")]), d[("mini", "alone")], SAME))
    best = "mini" if pct(em[("mini", "plain")]) >= pct(em[("tiny", "plain")]) else "tiny"
    s = share[best][0]
    print("  F: %s (BERT-%s keeps %.2f of the exact match of the page as it is on the swapped page, the device %.2f; "
          "%.2f and more is to follow, less than %.2f is not to)" % (
              "a small BERT follows the edited page too: to follow the page is what a reader that gives a run of it "
              "does" if s >= FOLLOW else
              "a small BERT does not follow the edited page" if s < HALF else
              "a small BERT follows the edited page by a half", best, s, share["blind"][0], FOLLOW, HALF))
    print("  for reading: on the page found first the device against BERT-tiny %+.1f points, against BERT-mini %+.1f; "
          "F1 on its own page: the device %.1f, BERT-tiny %.1f, BERT-mini %.1f; the made-up string keeps %.2f at the "
          "device, %.2f at BERT-tiny, %.2f at BERT-mini" % (
              d[("tiny", "sole")], d[("mini", "sole")], pct(f1[("blind", "alone")]), pct(f1[("tiny", "alone")]),
              pct(f1[("mini", "alone")]), share["blind"][1], share["tiny"][1], share["mini"][1]))


if __name__ == "__main__":
    main()
