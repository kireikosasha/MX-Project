"""Stage 176: the decision.  The answers the reference wrote by itself (gen176.py) and the answers the device gave
by its third reading (stage 175) are scored by the same rules of SQuAD on the same questions of the test half.

    python decide176.py --data data --gold gold.json --device ../stage175/data/answers
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage175"))
from span175 import scores_of  # noqa: E402

SAME, ENDS = 3.0, 90.0
TEXTS = (("alone", "the question alone under its page", "E"),
         ("sole", "the question alone under the page a search found", "F"))
READERS = ("span", "look")


def lines(path):
    with open(path) as fh:
        return [json.loads(l) for l in fh]


def marked(rows, gold, part):
    out = {}
    for r in rows:
        if r["part"] == part:
            r["em"], r["f1"] = scores_of(r["answer"], gold[r["uuid"]])
            out[r["uuid"]] = r
    return out


def pct(v):
    return 100.0 * float(np.mean(v)) if len(v) else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--device", required=True, help="the folder with the answers of stage 175")
    args = ap.parse_args()
    with open(args.gold) as fh:
        gold = json.load(fh)
    have = all(os.path.exists(os.path.join(args.device, "%s.%s.jsonl" % (r, t))) for r in READERS for t, _, _ in TEXTS)
    best = None
    if have:  # the reader of stage 175: the better one on the dev half of the questions alone
        dev = {}
        for r in READERS:
            rows = list(marked(lines(os.path.join(args.device, "%s.alone.jsonl" % r)), gold, "dev").values())
            dev[r] = (pct([x["em"] for x in rows]), pct([x["f1"] for x in rows]))
        best = max(READERS, key=lambda r: dev[r])
    print("Stage 176: the reference gives its answers by itself -- the same measure as the device of stage 175")
    print()
    for text, what, rule in TEXTS:
        ref = marked(lines(os.path.join(args.data, "gpt176.%s.jsonl" % text)), gold, "test")
        us = sorted(ref)
        r_em = np.array([ref[u]["em"] for u in us], dtype=bool)
        print("  %s (%s), the test half, %d questions:" % (text, what, len(us)))
        print("    the reference (GPT-2 small of stage 165, 124.4 million weights): the exact match %5.1f %%, F1 %5.1f %%; "
              "the line ended at %.1f %% of its answers, %.1f tokens an answer, %d pages cut" % (
                  pct(r_em), pct([ref[u]["f1"] for u in us]), pct([ref[u]["ended"] for u in us]),
                  float(np.mean([ref[u]["tokens"] for u in us])), sum(ref[u]["cut"] for u in us)))
        if text == "alone":
            ended = pct([ref[u]["ended"] for u in us])
            print("  G: %s (%.1f %% of the answers end with the end of a line before 40 tokens; the threshold is %.0f %%)" % (
                "the reference ends its answers" if ended >= ENDS else "the reference does not always end its answers",
                ended, ENDS))
        if not have:
            print("  %s: not decided -- the device has no answers (stage 175)" % rule)
            continue
        dev_rows = marked(lines(os.path.join(args.device, "%s.%s.jsonl" % (best, text))), gold, "test")
        assert set(dev_rows) == set(us), "the device and the reference answered other questions"
        d_em = np.array([dev_rows[u]["em"] for u in us], dtype=bool)
        d = pct(d_em) - pct(r_em)
        print("    the device (the reader %s of stage 175): the exact match %5.1f %%, F1 %5.1f %%; both right %d, only the "
              "device %d, only the reference %d, neither %d" % (
                  best, pct(d_em), pct([dev_rows[u]["f1"] for u in us]), int((d_em & r_em).sum()),
                  int((d_em & ~r_em).sum()), int((~d_em & r_em).sum()), int((~d_em & ~r_em).sum())))
        print("  %s: the device %s (%+.1f points of the exact match; the threshold is %.1f)" % (
            rule, "gives the answer more often than the reference" if d >= SAME else
            "gives the answer less often than the reference" if d <= -SAME else
            "gives the answer as often as the reference", d, SAME))


if __name__ == "__main__":
    main()
