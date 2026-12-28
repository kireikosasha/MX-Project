"""Stage 199: the decision.  Three readers answer the questions of SQuAD alone under their pages (alone8) and the
questions of the five other sets of stage 188 (other8-1, other8-2), over the states the cell keeps in this stage:

    blind   the reader of stage 177 as it is, taught on the questions of SQuAD only
    mixed   it, taught further on a school text of SQuAD and on texts of three other sets (tune199.py)
    home    it, taught further on the school text of SQuAD alone -- the control

Two of the five sets (NaturalQuestionsShort, HotpotQA) have questions of their training files in the school of
mixed; three (RelationExtraction, DROP, BioASQ) have none.  An answer is scored by the rules of SQuAD against every
answer of the list of its question.

    python decide199.py --answers data/answers --logs logs --probes other-probes-1.jsonl other-probes-2.jsonl
                        --gold-other gold.json --gold gold.json --was ANSWERS188 --was-alone blind.alone.jsonl
                        [--trial]

--trial: the readers of the trial, the dev half of alone8 only; no rule is read.
"""
import argparse
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage188"))
from decide188 import SETS, chance, pct, rows, scores_of  # noqa: E402  (it puts stage 175 on the path)

LIFTS, NOTHING, PAYS = 3.0, 1.0, 2.0
READERS = (("blind", "the reader of stage 177 as it is"),
           ("mixed", "taught further on SQuAD and three other sets"),
           ("home", "taught further on SQuAD alone"))
OTHER = ("re", "drop", "bio")  # no question of these sets is in any school
OWN = ("nq", "hotpot")         # questions of their training files are in the school of mixed
NAME = {short: name for short, name, _ in SETS}
WAS = dict(re=39.2, nq=28.9, drop=6.1, hotpot=18.6, bio=28.0)        # blind in stage 188, the test part
REFERENCE = dict(re=57.3, nq=27.5, drop=12.2, hotpot=33.6, bio=33.0)  # GPT-2 small of stage 165 there
HOME, HOME_REFERENCE = 56.1, 54.2


def middle(em, shorts):
    return float(np.mean([em[s] for s in shorts]))


def school(logs, name):
    path = os.path.join(logs, "tune-%s.log" % name)
    if not os.path.exists(path):
        return
    with open(path) as fh:
        lines = fh.read().split("\n")
    for line in lines:
        m = re.match(r"TUNE199 on .*? is taught further on (.*?) \(\d+ s\)$", line)
        if m:
            print("  the school of %s: %s" % (name, m.group(1)))
        elif line.startswith("epoch "):
            print("    %s" % line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True, help="the folder with NAME.alone.jsonl, NAME.o1.jsonl, NAME.o2.jsonl")
    ap.add_argument("--logs", required=True)
    ap.add_argument("--probes", nargs="+", required=True, help="the probes of the two texts of stage 188")
    ap.add_argument("--gold-other", required=True, help="the answers of the five sets (text188.py)")
    ap.add_argument("--gold", required=True, help="the answers people gave to the questions of SQuAD (gold175.py)")
    ap.add_argument("--was", required=True, help="the folder with the answers blind gave in stage 188")
    ap.add_argument("--was-alone", required=True, help="the answers blind gave to alone8 in stage 177")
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
    texts = ("alone",) if args.trial else ("alone", "o1", "o2")
    said = {}
    for who, _ in READERS:
        said[who] = {}
        for text in texts:
            for a in rows(os.path.join(args.answers, "%s.%s.jsonl" % (who, text))):
                assert a["uuid"] not in said[who]
                said[who][a["uuid"]] = a

    def marks(who, keys):
        return np.array([scores_of(said[who][u]["answer"], gold[u]) for u in keys]).reshape(-1, 2)

    print("Stage 199: a school of several sets -- the reader of the device is taught further on questions of three "
          "other sets")
    print()
    for who, what in READERS:
        print("  %-6s %s" % (who + ":", what))
    for who in ("mixed", "home"):
        school(args.logs, who)
    print()
    print("  at home (the questions of SQuAD alone under their pages), the exact match / F1:")
    alone = {}
    for part in ("dev", "test"):
        keys = sorted(u for u, a in said["blind"].items() if a["cond"] == "alone" and a["part"] == part)
        if not keys:
            continue
        for who, _ in READERS:
            assert all(u in said[who] for u in keys), "%s has not answered all of alone8, %s" % (who, part)
        got = {who: marks(who, keys) for who, _ in READERS}
        alone[part] = {who: pct(got[who][:, 0]) for who in got}
        a = int((got["mixed"][:, 0] * (1 - got["blind"][:, 0])).sum())
        b = int(((1 - got["mixed"][:, 0]) * got["blind"][:, 0]).sum())
        print("    the %s half, %d questions: %s; mixed against blind: only mixed right %d, only blind %d (such a "
              "split by chance: %.3f)" % (part, len(keys), "; ".join(
                  "%s %.1f / %.1f" % (who, pct(got[who][:, 0]), pct(got[who][:, 1])) for who, _ in READERS),
                  a, b, chance(a, b)))
    old = {a["uuid"]: a["answer"] for a in rows(args.was_alone)}
    both = [u for u, a in said["blind"].items() if a["cond"] == "alone" and u in old]
    print("    the check: over the states of this stage blind gives the answer it gave in stage 177 at %d of %d "
          "questions" % (sum(said["blind"][u]["answer"] == old[u] for u in both), len(both)))
    print()
    if args.trial:
        print("  a trial: the readers were taught a few blocks, only the dev half of alone8 is read; no rule is read")
        return
    old = {}
    for n in (1, 2):
        for a in rows(os.path.join(args.was, "blind.o%d.jsonl" % n)):
            old[a["uuid"]] = a["answer"]
    em = {}
    for part in ("dev", "test"):
        em[part] = {who: {} for who, _ in READERS}
        print("  the questions of other people, the %s part, the exact match / F1:" % part)
        for short, name, _ in SETS:
            keys = sorted(u for u, p in probes.items() if p["cond"] == short and p["part"] == part)
            for who, _ in READERS:
                assert all(u in said[who] for u in keys), "%s has not answered all of %s, %s" % (who, short, part)
            got = {who: marks(who, keys) for who, _ in READERS}
            for who in got:
                em[part][who][short] = pct(got[who][:, 0])
            m, b = got["mixed"][:, 0], got["blind"][:, 0]
            only, lost = int((m * (1 - b)).sum()), int(((1 - m) * b).sum())
            print("    %-22s %4d questions (%s): %s; mixed against blind: both right %d, only mixed %d, only blind "
                  "%d (such a split by chance: %.3f)" % (
                      name + ":", len(keys), "in the school of mixed" if short in OWN else "in no school",
                      "; ".join("%s %5.1f / %5.1f" % (who, pct(got[who][:, 0]), pct(got[who][:, 1]))
                                for who, _ in READERS), int((m * b).sum()), only, lost, chance(only, lost)))
        for label, shorts in (("the three sets with no question in a school", OTHER),
                              ("the two sets with questions in the school of mixed", OWN),
                              ("the five sets", tuple(s for s, _, _ in SETS))):
            print("    in the middle of %s: %s" % (label, "; ".join(
                "%s %.1f" % (who, middle(em[part][who], shorts)) for who, _ in READERS)))
        print()
    keys = [u for u in probes if u in old]
    same = sum(said["blind"][u]["answer"] == old[u] for u in keys)
    print("  the check: over the states of this stage blind gives the answer it gave in stage 188 at %d of %d "
          "questions; its exact match in the test part then and now: %s" % (same, len(keys), ", ".join(
              "%s %.1f and %.1f" % (NAME[s], WAS[s], em["test"]["blind"][s]) for s, _, _ in SETS)))
    if same < 0.99 * len(keys):
        print("  the states of this stage are not the states of stage 188: no rule is read")
        sys.exit(1)
    t = em["test"]
    print()
    base = max(middle(t["blind"], OTHER), middle(t["home"], OTHER))
    gain = middle(t["mixed"], OTHER) - base
    print("  U: a school of several sets %s (the three sets with no question in a school, the test part: mixed %.1f "
          "%% in the middle against %.1f %% of blind and %.1f %% of home; %+.1f points to the better of the two; "
          "%.1f and more is to teach, %.1f and less is not to)" % (
              "teaches to read the questions of other people" if gain >= LIFTS else (
                  "does not teach to read the questions of other people" if gain <= NOTHING else
                  "teaches to read the questions of other people a little"),
              middle(t["mixed"], OTHER), middle(t["blind"], OTHER), middle(t["home"], OTHER), gain, LIFTS, NOTHING))
    base = max(middle(t["blind"], OWN), middle(t["home"], OWN))
    gain = middle(t["mixed"], OWN) - base
    print("  V: the school %s (the two sets with questions of their training files in the school, the test part: "
          "mixed %.1f %% in the middle against %.1f %% of blind and %.1f %% of home; %+.1f points to the better of "
          "the two; the threshold is %.1f)" % (
              "teaches the sets it holds" if gain >= LIFTS else "does not teach even the sets it holds",
              middle(t["mixed"], OWN), middle(t["blind"], OWN), middle(t["home"], OWN), gain, LIFTS))
    loss = alone["test"]["mixed"] - alone["test"]["blind"]
    print("  S: the reader taught on several sets %s (the test half of the questions of SQuAD alone under their "
          "pages: %.1f %% against %.1f %% of blind, %+.1f; home %.1f %%; a loss of %.1f and more is to pay)" % (
              "pays with the questions of SQuAD" if loss <= -PAYS else "keeps the questions of SQuAD",
              alone["test"]["mixed"], alone["test"]["blind"], loss, alone["test"]["home"], PAYS))
    five = tuple(s for s, _, _ in SETS)
    print("  for reading: a set by a set, mixed against blind: %s; home against blind: %s" % (
        ", ".join("%s %+.1f" % (NAME[s], t["mixed"][s] - t["blind"][s]) for s in five),
        ", ".join("%s %+.1f" % (NAME[s], t["home"][s] - t["blind"][s]) for s in five)))
    print("  for reading: of what it answers at home a reader keeps on the five sets: blind %.2f, mixed %.2f, home "
          "%.2f; the reference of stage 188 (GPT-2 small taught on SQuAD only) kept %.2f of its %.1f %%: %s" % (
              middle(t["blind"], five) / alone["test"]["blind"], middle(t["mixed"], five) / alone["test"]["mixed"],
              middle(t["home"], five) / alone["test"]["home"], middle(REFERENCE, five) / HOME_REFERENCE,
              HOME_REFERENCE, ", ".join("%s %.1f" % (NAME[s], REFERENCE[s]) for s in five)))
    print("  for reading: mixed against the reference in the middle: the three sets with no question in a school "
          "%.1f %% against %.1f %%, the two sets of the school %.1f %% against %.1f %%, the five %.1f %% against "
          "%.1f %%" % (middle(t["mixed"], OTHER), middle(REFERENCE, OTHER), middle(t["mixed"], OWN),
                       middle(REFERENCE, OWN), middle(t["mixed"], five), middle(REFERENCE, five)))


if __name__ == "__main__":
    main()
