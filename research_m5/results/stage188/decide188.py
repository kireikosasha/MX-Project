"""Stage 188: the decision.  The questions of five other sets (text188.py) stand alone under their paragraphs.  The
device without the pointers (blind of stage 177, taught on the questions of SQuAD only) gives a run of words of the
page; the reference (GPT-2 small of stage 165, taught in the same school) writes its answer by itself (gen176.py).
An answer is scored by the rules of SQuAD against every answer of the list of its question.

    python decide188.py --answers data/answers --reference data --probes data/other-probes-1.jsonl
                        data/other-probes-2.jsonl --gold data/gold.json [--trial]

--trial: the dev part only, the reference only where it has written; no rule is read.
"""
import argparse
import collections
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage175"))
from span175 import scores_of  # noqa: E402

SAME, READS, NOT = 3.0, 0.50, 0.25
CELL, READER, GPT = 1364441, 340722, 124439808
HOME = dict(device=56.1, reference=54.2)  # the exact match on the test half of SQuAD, the question alone (176, 179)
SETS = (("re", "RelationExtraction", "sentences of Wikipedia, questions from templates of relations"),
        ("nq", "NaturalQuestionsShort", "paragraphs of Wikipedia, queries typed into a search engine"),
        ("drop", "DROP", "paragraphs of Wikipedia, questions that compare and count"),
        ("hotpot", "HotpotQA", "two paragraphs of Wikipedia, questions that need both"),
        ("bio", "BioASQ", "abstracts of biomedical papers, not Wikipedia"))
WIKI = ("re", "nq", "drop", "hotpot")


def pct(v):
    return 100.0 * float(np.mean(v)) if len(v) else float("nan")


def chance(a, b):
    """How often a split at least as uneven as a against b comes by chance when both sides are equally likely."""
    n, k = a + b, min(a, b)
    if n == 0:
        return 1.0
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n)


def rows(path):
    with open(path) as fh:
        return [json.loads(line) for line in fh]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True, help="the folder with blind.o1.jsonl and blind.o2.jsonl")
    ap.add_argument("--reference", required=True, help="the folder with gpt176.o1.jsonl and gpt176.o2.jsonl")
    ap.add_argument("--probes", nargs="+", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--trial", action="store_true")
    args = ap.parse_args()
    with open(args.gold) as fh:
        gold = json.load(fh)
    probes = {}
    for path in args.probes:
        for p in rows(path):
            assert p["uuid"] not in probes
            probes[p["uuid"]] = p
    said = {}
    for who, folder, stem in (("device", args.answers, "blind"), ("reference", args.reference, "gpt176")):
        said[who] = {}
        for n in range(1, len(args.probes) + 1):
            for a in rows(os.path.join(folder, "%s.o%d.jsonl" % (stem, n))):
                assert a["uuid"] not in said[who] and probes[a["uuid"]]["cond"] == a["cond"]
                said[who][a["uuid"]] = a
    print("Stage 188: questions of other people -- the device taught on SQuAD reads five other sets")
    print()
    print("  the device: the cell (%d weights) and the reader blind (%d), %d weights; the reference: GPT-2 small, %d "
          "weights, writes by itself" % (CELL, READER, CELL + READER, GPT))
    print("  at home (the test half of SQuAD, the question alone under its page): the device %.1f %%, the reference "
          "%.1f %% of the exact match" % (HOME["device"], HOME["reference"]))
    em = collections.defaultdict(dict)
    for part in ("dev", "test"):
        if args.trial and part == "test":
            continue
        print()
        print("  the %s part, the exact match / F1; then the pairs of the device and the reference:" % part)
        for short, name, what in SETS:
            keys = sorted(u for u, p in probes.items() if p["cond"] == short and p["part"] == part)
            if not args.trial:
                for who in said:
                    assert all(u in said[who] for u in keys), "%s has not answered all of %s, %s" % (who, short, part)
            have = [u for u in keys if u in said["device"]]
            d = np.array([scores_of(said["device"][u]["answer"], gold[u]) for u in have]).reshape(-1, 2)
            both = [u for u in have if u in said["reference"]]
            dd = np.array([scores_of(said["device"][u]["answer"], gold[u]) for u in both]).reshape(-1, 2)
            rr = np.array([scores_of(said["reference"][u]["answer"], gold[u]) for u in both]).reshape(-1, 2)
            em[part][short] = (pct(d[:, 0]), pct(rr[:, 0]))
            reach = pct([bool(said["device"][u].get("reach")) for u in have])
            a, b = int((dd[:, 0] * (1 - rr[:, 0])).sum()), int(((1 - dd[:, 0]) * rr[:, 0]).sum())
            print("    %-22s %4d questions: the device %5.1f / %5.1f (the answer under the question is a run in its "
                  "reach at %5.1f %%); the reference %5.1f / %5.1f on %d of them; both right %d, only the device %d, "
                  "only the reference %d, neither %d (such a split by chance: %.3f)" % (
                      name + ":", len(have), pct(d[:, 0]), pct(d[:, 1]), reach, pct(rr[:, 0]), pct(rr[:, 1]),
                      len(both), int((dd[:, 0] * rr[:, 0]).sum()), a, b, len(both) - a - b - int(
                          (dd[:, 0] * rr[:, 0]).sum()), chance(a, b)))
        if part == "dev" and not args.trial:
            continue
        for short, name, what in SETS:
            print("      %-22s %s" % (name + ":", what))
    print()
    if args.trial:
        print("  a trial: only the dev part is read, the reference has written a few answers; no rule is read")
        return
    t = em["test"]
    dev = float(np.mean([t[s][0] for s, _, _ in SETS]))
    ref = float(np.mean([t[s][1] for s, _, _ in SETS]))
    gap = dev - ref
    print("  X: on the questions of other people the device answers %s the reference (%+.1f points of the exact "
          "match in the middle of the five sets: %.1f %% against %.1f %%; the threshold is %.1f; at home %+.1f)" % (
              "more often than" if gap >= SAME else ("less often than" if gap <= -SAME else "as often as"), gap, dev,
              ref, SAME, HOME["device"] - HOME["reference"]))
    kept = dev / HOME["device"]
    print("  Y: the device %s (%.1f %% in the middle of the five sets is %.2f of its %.1f %% at home; %.2f and more "
          "is to read them, less than %.2f is not to)" % (
              "reads the questions of other people" if kept >= READS else (
                  "does not read the questions of other people" if kept < NOT else
                  "reads the questions of other people by half"), dev, kept, HOME["device"], READS, NOT))
    print("  for reading: the reference keeps %.2f of its %.1f %% at home; a set by a set, the device against the "
          "reference: %s" % (ref / HOME["reference"], HOME["reference"], ", ".join(
              "%s %+.1f" % (name, t[s][0] - t[s][1]) for s, name, _ in SETS)))
    wiki = [float(np.mean([t[s][i] for s in WIKI])) for i in (0, 1)]
    print("  for reading: the text that is not Wikipedia (BioASQ) against the four sets of Wikipedia in the middle: "
          "the device %.1f %% against %.1f %%, the reference %.1f %% against %.1f %%" % (
              t["bio"][0], wiki[0], t["bio"][1], wiki[1]))


if __name__ == "__main__":
    main()
