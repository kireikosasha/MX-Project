"""Stage 175: the decision.  The answers the third readers gave (span175.py read) are scored by the rules of SQuAD
against every answer people gave; the reader is chosen by the dev half of the questions alone, the rules of README
are read on the test half.

    python decide175.py --data data --gold data/gold.json [--part dev]
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from span175 import scores_of  # noqa: E402

HALF = math.log(0.5)
R = os.path.join(HERE, "..")
READERS = (("span", "goes over the words"), ("look", "also looks at the words of the question"))
TEXTS = (("alone", "the question alone under its page", os.path.join(R, "stage162", "data", "alone-probes.jsonl"),
          os.path.join(R, "stage168", "data", "ll", "shuf5.alone.npy"),
          os.path.join(R, "stage165", "data", "gpt165.alone.jsonl")),
         ("sole", "the question alone under the page a search found",
          os.path.join(R, "stage168", "data", "sole", "sole-probes.jsonl"),
          os.path.join(R, "stage168", "data", "ll", "shuf5.sole.npy"),
          os.path.join(R, "stage168", "data", "gpt165.sole.jsonl")))
SAME, WINDOW, LOGISTIC, HOLDS, CLEANS, HELPS = 3.0, 20.2, 51.0, 0.75, 3.0, 2.0


def lines(path):
    with open(path) as fh:
        return [json.loads(l) for l in fh]


def pct(flags):
    return 100.0 * float(np.mean(flags)) if len(flags) else float("nan")


def rows_of(data, reader, text, gold, part):
    """The answers of a reader on a text for one half, with their marks: uuid -> the row."""
    out = {}
    for r in lines(os.path.join(data, "answers", "%s.%s.jsonl" % (reader, text))):
        if r["part"] != part:
            continue
        r["em"], r["f1"] = scores_of(r["answer"], gold[r["uuid"]])
        assert r["uuid"] not in out
        out[r["uuid"]] = r
    return out


def stored(probes, ll, ref, part):
    """What stage 168 kept for the same questions: whether the device followed the answer (every byte more than a
    half), the probes, and the reference's two shares (written, the first choice at every token)."""
    probes = {p["uuid"]: p for p in probes if p["part"] == part}
    written = {u: bool((ll[p["at"]:p["at"] + p["length"]] > HALF).all()) for u, p in probes.items()}
    ref = [r for r in ref if r["part"] == part]
    return probes, written, (pct([r["least"] > HALF for r in ref]), pct([r["greedy"] for r in ref]), len(ref))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--part", choices=("dev",), help="a trial: the dev half only, no rules")
    args = ap.parse_args()
    with open(args.gold) as fh:
        gold = json.load(fh)
    kept = {name: (lines(probes), np.load(ll), lines(ref)) for name, _, probes, ll, ref in TEXTS}
    got = {(reader, text, part): rows_of(args.data, reader, text, gold, part)
           for reader, _ in READERS for text, _, _, _, _ in TEXTS for part in (("dev",) if args.part else ("dev", "test"))}
    for (reader, text, part), rows in got.items():
        probes = stored(*kept[text], part)[0]
        assert set(rows) == set(probes), "%s on %s (%s): %d answers for %d questions" % (
            reader, text, part, len(rows), len(probes))

    def marks(reader, text, part):
        rows = list(got[(reader, text, part)].values())
        return pct([r["em"] for r in rows]), 100.0 * float(np.mean([r["f1"] for r in rows])), len(rows)

    print("Stage 175: the pointer gives a run of words -- a third reading that ends the answer")
    print()
    print("  the dev half of the questions alone (the reader is chosen here):")
    dev = {}
    for reader, what in READERS:
        dev[reader] = marks(reader, "alone", "dev")
        print("    %-5s (%s): the exact match %5.1f %%, F1 %5.1f %% of %d answers" % ((reader, what) + dev[reader]))
    best = max(READERS, key=lambda r: (dev[r[0]][0], dev[r[0]][1]))[0]
    other = [r for r, _ in READERS if r != best][0]
    d = dev["look"][0] - dev["span"][0]
    print("  V: the reader taken is %s; looking at the words of the question %s (%+.1f points of the exact match on "
          "the dev half; the threshold is %.1f)" % (
              best, "helps" if d >= HELPS else "hurts" if d <= -HELPS else "changes little", d, HELPS))
    if args.part:
        for text, what, _, _, _ in TEXTS:
            print("  %s, the dev half: %s" % (text, "; ".join("%s: the exact match %.1f %%, F1 %.1f %% of %d" % (
                (r,) + marks(r, text, "dev")) for r, _ in READERS)))
        print("  a trial: the test half is not read, no rule is decided")
        return

    print()
    res = {}
    for text, what, _, _, _ in TEXTS:
        print("  %s (%s):" % (text, what))
        for part in ("dev", "test"):
            probes, written, ref = stored(*kept[text], part)
            rows = got[(best, text, part)]
            us = sorted(rows)
            em = np.array([rows[u]["em"] for u in us], dtype=bool)
            wr = np.array([written[u] for u in us])
            res[(text, part)] = dict(em=pct(em), f1=marks(best, text, part)[1], written=pct(wr), n=len(us), rows=rows,
                                     probes=probes, us=us, hit=em)
            print("    the %-4s half, %d questions: the exact match %5.1f %%, F1 %5.1f %%; the device followed the "
                  "answer (stage 168: every byte more than a half) at %5.1f %%; both at %.1f %%" % (
                      part, len(us), pct(em), res[(text, part)]["f1"], pct(wr), pct(em & wr)))
            print("        the answer is a run among the candidates at %.1f %% (the exact match there %.1f %%); the "
                  "run begins where a right one does at %.1f %%, the device's first choice does at %.1f %%" % (
                      pct([rows[u]["reach"] for u in us]), pct([rows[u]["em"] for u in us if rows[u]["reach"]]),
                      pct([rows[u]["begins"] for u in us]), pct([rows[u]["pointed"] for u in us])))
            print("        the other reader (%s): the exact match %5.1f %%, F1 %5.1f %%; the reference (GPT-2 small "
                  "of stage 165, %d answers): written %.1f %%, its first choice at every token of the answer %.1f %%" % (
                      (other,) + marks(other, text, part)[:2] + (ref[2], ref[0], ref[1])))
    print()
    a, s = res[("alone", "test")], res[("sole", "test")]
    d = a["em"] - a["written"]
    print("  A: on its own page the device %s (the exact match %.1f %% against %.1f %% followed: %+.1f points; the "
          "threshold is %.1f)" % (
              "gives the answer more often than it followed it" if d >= SAME else
              "gives the answer less often than it followed it" if d <= -SAME else
              "gives the answer as often as it followed it", a["em"], a["written"], d, SAME))
    print("  B: F1 %.1f %% is %s (the sliding window of the paper of SQuAD has %.1f %%, its logistic regression "
          "%.1f %%, on the whole dev set)" % (
              a["f1"], "at the level of the logistic regression of the paper of SQuAD or above" if a["f1"] >= LOGISTIC
              else "between the sliding window and the logistic regression of the paper of SQuAD" if a["f1"] > WINDOW
              else "not above the sliding window of the paper of SQuAD", WINDOW, LOGISTIC))
    ratio = s["em"] / max(a["em"], 1e-9)
    found = np.array([bool(s["probes"][u]["found"]) for u in s["us"]])
    print("  C: %s: on the page a search found the exact match is %.1f %%, %.2f of %.1f %% on the page given (the "
          "threshold is %.2f); the search finds the page of the question at %.1f %%: the exact match there %.1f %%, "
          "on the other pages %.1f %%" % (
              "the search holds the answer" if ratio >= HOLDS else "the search drops the answer", s["em"], ratio,
              a["em"], HOLDS, pct(found), pct(s["hit"][found]), pct(s["hit"][~found])))
    judge = np.array([s["rows"][u]["judge"] for u in s["us"]], dtype=np.float64)
    assert np.isfinite(judge).all(), "the judge has not read the page a search found"
    loud = judge <= 0.5
    d = pct(s["hit"][loud]) - s["em"]
    print("  D: %s: where the judge speaks (\"none of them\" at most a half: %d of %d questions, %.1f %%) the exact "
          "match is %.1f %% against %.1f %% of all (%+.1f points; the threshold is %.1f); of all the questions the "
          "device with the judge answers right %.1f %%; where the judge is silent the exact match would be %.1f %%" % (
              "silence by the judge cleans the answers given" if d >= CLEANS else
              "silence by the judge does not clean the answers given", int(loud.sum()), len(loud), pct(loud),
              pct(s["hit"][loud]), s["em"], d, CLEANS, 100.0 * float((s["hit"] & loud).mean()), pct(s["hit"][~loud])))
    print()
    print("  for reading: the exact match by the words of the first answer people gave (the test half, alone):")
    by = {}
    for u in a["us"]:
        k = min(len(gold[u][0].split()), 5)
        by.setdefault(k, []).append(a["rows"][u]["em"])
    print("    " + "; ".join("%s%d word%s: %.1f %% of %d" % ("" if k < 5 else "at least ", k, "" if k == 1 else "s",
                                                       pct(v), len(v)) for k, v in sorted(by.items())))


if __name__ == "__main__":
    main()
