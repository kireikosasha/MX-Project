"""Stage 205: the decision.  Two devices of one make -- a frozen net that has read, and a reader of one shape taught
over its states in one school of SQuAD:

    cell   the cell of the device (dm-256, 1 364 441 weights: 90 MB of enwik8 three times, the library beside it)
           and blind (stage 177)
    tiny   a small BERT as it was pre-trained (4 369 408 weights without the layer that guesses words: 3.3 billion
           words read, nothing taught after) and a reader of the shape of blind taught over its states (this stage)

Each answers the questions of SQuAD alone under their pages (alone8) and the questions of the five other sets of
stage 188 (other8-1, other8-2).  An answer is scored by the rules of SQuAD against every answer of the list of its
question.

    python decide205.py --answers data/answers --wide ANSWERS199 --logs logs
                        --probes other-probes-1.jsonl other-probes-2.jsonl --gold-other gold.json --gold gold.json
                        [--trial]

--answers   the folder with tiny.alone.jsonl, tiny.o1.jsonl, tiny.o2.jsonl (this stage)
--wide      the folder with blind.alone.jsonl, blind.o1.jsonl, blind.o2.jsonl (the device over the cell)
--logs      the folder with teach-tiny.log (the school of the new reader)
--trial     the dev parts only, and of them the questions the trial has answered; no rule is read
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage188"))
sys.path.insert(0, os.path.join(HERE, "..", "stage199"))
from decide188 import SETS, chance, pct, rows, scores_of  # noqa: E402  (it puts stage 175 on the path)
from kinds199 import thing  # noqa: E402

BROAD, NARROW, SAME = 0.55, 0.47, 3.0
WHO = (("cell", "blind"), ("tiny", "tiny"))
NAME = {short: name for short, name, _ in SETS}
FIVE = tuple(short for short, _, _ in SETS)
REFERENCE = dict(re=57.3, nq=27.5, drop=12.2, hotpot=33.6, bio=33.0)  # GPT-2 small of stage 165, the test part
HOME_REFERENCE = 54.2


def middle(em):
    return float(np.mean([em[s] for s in FIVE]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True)
    ap.add_argument("--wide", required=True)
    ap.add_argument("--logs", default="")
    ap.add_argument("--probes", nargs="+", required=True, help="the probes of the two texts of stage 188")
    ap.add_argument("--gold-other", required=True, help="the answers of the five sets (text188.py)")
    ap.add_argument("--gold", required=True, help="the answers people gave to the questions of SQuAD (gold175.py)")
    ap.add_argument("--trial", action="store_true")
    args = ap.parse_args()
    with open(args.gold) as fh:
        gold = json.load(fh)
    with open(args.gold_other) as fh:
        gold.update(json.load(fh))
    probes = {}
    for path in args.probes:
        for p in rows(path):
            assert p["uuid"] not in probes
            probes[p["uuid"]] = p
    parts = ("dev",) if args.trial else ("dev", "test")
    said = {}
    for who, stem in WHO:
        said[who] = {}
        for text in ("alone", "o1", "o2"):
            for a in rows(os.path.join(args.wide if who == "cell" else args.answers, "%s.%s.jsonl" % (stem, text))):
                assert a["uuid"] not in said[who]
                said[who][a["uuid"]] = a

    def marks(who, keys):
        return np.array([scores_of(said[who][u]["answer"], gold[u]) for u in keys]).reshape(-1, 2)

    def split(got):
        x, y = got["tiny"][:, 0], got["cell"][:, 0]
        only, lost = int((x * (1 - y)).sum()), int(((1 - x) * y).sum())
        return "both right %d, only tiny %d, only cell %d (such a split by chance: %.3f)" % (
            int((x * y).sum()), only, lost, chance(only, lost))

    print("Stage 205: whose states carry the breadth -- the reader of the device over the states of a small BERT "
          "that nobody taught to answer, next to the device (the same reader over the states of the cell)")
    print()
    log = os.path.join(args.logs, "teach-tiny.log") if args.logs else ""
    if log and os.path.exists(log):
        with open(log) as fh:
            for line in fh.read().split("\n"):
                if line.startswith(("SPAN177 teach on", "epoch ", "SPAN177 teach done")):
                    print("  the school of tiny: %s" % line[:260])
        print()

    print("  at home (the questions of SQuAD alone under their pages), the exact match / F1:")
    alone = {}
    for part in parts:
        keys = sorted(u for u, a in said["cell"].items() if a["cond"] == "alone" and a["part"] == part)
        if args.trial:
            keys = [u for u in keys if u in said["tiny"]]
        assert keys, "no answer of the %s half of alone8" % part
        assert all(u in said["tiny"] for u in keys), "tiny has not answered all of alone8, %s" % part
        got = {who: marks(who, keys) for who, _ in WHO}
        alone[part] = {who: pct(got[who][:, 0]) for who in got}
        print("    the %s half, %d questions: %s; %s" % (part, len(keys), "; ".join(
            "%s %.1f / %.1f" % (who, pct(got[who][:, 0]), pct(got[who][:, 1])) for who, _ in WHO), split(got)))
    print()
    em, kind = {}, {}
    for part in parts:
        em[part] = {who: {} for who, _ in WHO}
        kind[part] = {who: {} for who, _ in WHO}
        print("  the questions of other people, the %s part, the exact match / F1:" % part)
        for short, name, _ in SETS:
            keys = sorted(u for u, p in probes.items() if p["cond"] == short and p["part"] == part)
            if args.trial:
                keys = [u for u in keys if u in said["tiny"]]
            assert keys, "no answer of %s, %s" % (short, part)
            for who, _ in WHO:
                assert all(u in said[who] for u in keys), "%s has not answered all of %s, %s" % (who, short, part)
            got = {who: marks(who, keys) for who, _ in WHO}
            for who in got:
                em[part][who][short] = pct(got[who][:, 0])
                kind[part][who][short] = pct([thing(said[who][u]["answer"]) == thing(gold[u][0]) for u in keys])
            print("    %-22s %4d questions: %s; %s" % (name + ":", len(keys), "; ".join(
                "%s %5.1f / %5.1f" % (who, pct(got[who][:, 0]), pct(got[who][:, 1])) for who, _ in WHO), split(got)))
        print("    in the middle of the five sets: %s" % "; ".join(
            "%s %.1f" % (who, middle(em[part][who])) for who, _ in WHO))
        print("    of what it answers at home (the %s half) a device keeps on the five sets: %s" % (part, "; ".join(
            "%s %.2f" % (who, middle(em[part][who]) / max(alone[part][who], 1e-9)) for who, _ in WHO)))
        print("    the answer is a thing of the kind of the answer people gave (a number, a name, a common word), "
              "per cent of the questions: %s" % "; ".join("%s: %s" % (NAME[s], ", ".join(
                  "%s %.1f" % (who, kind[part][who][s]) for who, _ in WHO)) for s in FIVE))
        print()
    if args.trial:
        print("  a trial: the first bytes of the texts, a few blocks of the school, the dev parts only; no rule is "
              "read")
        return
    t, home = em["test"], alone["test"]
    mid = {who: middle(t[who]) for who, _ in WHO}
    share = {who: mid[who] / home[who] for who, _ in WHO}
    print("  D: the states of a small net that has read much %s (of its %.1f %% at home the reader over them keeps "
          "%.2f on the questions of other people, %.1f %% in the middle of the five sets; the device keeps %.2f of "
          "its %.1f %%; %.2f and more is to carry the breadth, %.2f and less is not to)" % (
              "carry the breadth" if share["tiny"] >= BROAD else (
                  "do not carry the breadth" if share["tiny"] <= NARROW else "carry a little of the breadth"),
              home["tiny"], share["tiny"], mid["tiny"], share["cell"], home["cell"], BROAD, NARROW))
    gap = mid["tiny"] - mid["cell"]
    print("  F: over the states of the small net the reader answers the questions of other people %s the device "
          "(%+.1f points of the exact match in the middle of the five sets: %.1f %% against %.1f %%; the threshold "
          "is %.1f)" % ("more often than" if gap >= SAME else ("less often than" if gap <= -SAME else "as often as"),
                        gap, mid["tiny"], mid["cell"], SAME))
    gap = home["tiny"] - home["cell"]
    print("  H: at home it answers %s the device (%+.1f points: %.1f %% against %.1f %% on the test half of the "
          "questions of SQuAD alone under their pages; the threshold is %.1f)" % (
              "more often than" if gap >= SAME else ("less often than" if gap <= -SAME else "as often as"),
              gap, home["tiny"], home["cell"], SAME))
    print("  for reading: a set by a set, tiny against the cell: %s" % ", ".join(
        "%s %+.1f" % (NAME[s], t["tiny"][s] - t["cell"][s]) for s in FIVE))
    print("  for reading: the reference of stage 188 (GPT-2 small taught whole on SQuAD only, 124 million weights) "
          "keeps %.2f of its %.1f %% at home: %s, %.1f in the middle" % (
              middle(REFERENCE) / HOME_REFERENCE, HOME_REFERENCE,
              ", ".join("%s %.1f" % (NAME[s], REFERENCE[s]) for s in FIVE), middle(REFERENCE)))


if __name__ == "__main__":
    main()
