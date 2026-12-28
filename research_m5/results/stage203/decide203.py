"""Stage 203: the decision.  Four readers answer the questions of SQuAD alone under their pages (alone8) and the
questions of the five other sets of stage 188 (other8-1, other8-2), over the states the cell keeps in this stage:

    blind    the reader of stage 177 as it is: it knows a word by the states of the cell only
    home     it, taught further on a school text of SQuAD (stage 199) -- the control
    counted  it with a vector for every word of the page and of the question, counted from the 900 MB of the
             library with no teaching (stage 201), taught further as home was (word203.py)
    given    the same with the vectors of GloVe (taught on a large text)

An answer is scored by the rules of SQuAD against every answer of the list of its question.

    python decide203.py --answers data/answers --logs logs --home-log tune-home.log
                        --probes other-probes-1.jsonl other-probes-2.jsonl --gold-other gold.json --gold gold.json
                        --was ANSWERS199 [--trial]

--trial: the readers of the trial, the dev parts only; no rule is read.
"""
import argparse
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage188"))
sys.path.insert(0, os.path.join(HERE, "..", "stage199"))
from decide188 import SETS, chance, pct, rows, scores_of  # noqa: E402  (it puts stage 175 on the path)
from kinds199 import thing  # noqa: E402

LIFTS, NOTHING, PAYS, MORE = 3.0, 1.0, 2.0, 2.0
RULE_SET = "re"
READERS = (("blind", "the reader of stage 177 as it is"),
           ("home", "taught further on a school text of SQuAD (stage 199): the control"),
           ("counted", "with the vectors of words counted from the library, taught further as home was"),
           ("given", "with the vectors of GloVe, taught further as home was"))
WORDY = ("counted", "given")
NAME = {short: name for short, name, _ in SETS}
FIVE = tuple(short for short, _, _ in SETS)
REFERENCE = dict(re=57.3, nq=27.5, drop=12.2, hotpot=33.6, bio=33.0)  # GPT-2 small of stage 165, the test part
HOME_REFERENCE = 54.2


def middle(em):
    return float(np.mean([em[s] for s in FIVE]))


def school(path, name, mark):
    if not os.path.exists(path):
        return
    with open(path) as fh:
        lines = fh.read().split("\n")
    for line in lines:
        m = re.match(mark, line)
        if m:
            print("  the school of %s: %s" % (name, m.group(1)))
        elif line.startswith("epoch "):
            print("    %s" % line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True, help="the folder with NAME.alone.jsonl, NAME.o1.jsonl, NAME.o2.jsonl")
    ap.add_argument("--logs", required=True)
    ap.add_argument("--home-log", required=True, help="how home was taught (tune-home.log of stage 199)")
    ap.add_argument("--probes", nargs="+", required=True, help="the probes of the two texts of stage 188")
    ap.add_argument("--gold-other", required=True, help="the answers of the five sets (text188.py)")
    ap.add_argument("--gold", required=True, help="the answers people gave to the questions of SQuAD (gold175.py)")
    ap.add_argument("--was", required=True, help="the folder with the answers blind and home gave in stage 199")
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
    for who, _ in READERS:
        said[who] = {}
        for text in ("alone", "o1", "o2"):
            for a in rows(os.path.join(args.answers, "%s.%s.jsonl" % (who, text))):
                assert a["uuid"] not in said[who]
                said[who][a["uuid"]] = a

    def marks(who, keys):
        return np.array([scores_of(said[who][u]["answer"], gold[u]) for u in keys]).reshape(-1, 2)

    def split(got, a, b):
        x, y = got[a][:, 0], got[b][:, 0]
        only, lost = int((x * (1 - y)).sum()), int(((1 - x) * y).sum())
        return "%s against %s: both right %d, only %s %d, only %s %d (such a split by chance: %.3f)" % (
            a, b, int((x * y).sum()), a, only, b, lost, chance(only, lost))

    print("Stage 203: the reader sees words -- a vector for every word of the page and of the question, added to "
          "what the reader makes of the states of the cell")
    print()
    for who, what in READERS:
        print("  %-8s %s" % (who + ":", what))
    school(args.home_log, "home", r"TUNE199 on .*? is taught further on (.*?) \(\d+ s\)$")
    for who in WORDY:
        school(os.path.join(args.logs, "tune-%s.log" % who), who,
               r"WORD203 tune on .*? gets the vectors of (.*?) \(\d+ s\)$")
    print()

    # the check: over the states of this stage blind and home answer as they did in stage 199
    same = {}
    for who in ("blind", "home"):
        old = {}
        for text in ("alone", "o1", "o2"):
            for a in rows(os.path.join(args.was, "%s.%s.jsonl" % (who, text))):
                old[a["uuid"]] = a["answer"]
        keys = [u for u in said[who] if u in old]
        same[who] = (sum(said[who][u]["answer"] == old[u] for u in keys), len(keys))
    print("  the check: over the states of this stage a reader gives the answer it gave in stage 199: %s" % "; ".join(
        "%s at %d of %d questions" % (who, same[who][0], same[who][1]) for who in ("blind", "home")))
    for who in ("blind", "home"):
        assert all(u in said[who] for u in said["counted"]), "%s has not answered what counted has" % who
    print()

    print("  at home (the questions of SQuAD alone under their pages), the exact match / F1:")
    alone = {}
    for part in parts:
        keys = sorted(u for u, a in said["blind"].items() if a["cond"] == "alone" and a["part"] == part)
        assert keys, "no answer of the %s half of alone8" % part
        for who, _ in READERS:
            assert all(u in said[who] for u in keys), "%s has not answered all of alone8, %s" % (who, part)
        got = {who: marks(who, keys) for who, _ in READERS}
        alone[part] = {who: pct(got[who][:, 0]) for who in got}
        print("    the %s half, %d questions: %s; %s" % (part, len(keys), "; ".join(
            "%s %.1f / %.1f" % (who, pct(got[who][:, 0]), pct(got[who][:, 1])) for who, _ in READERS),
            split(got, "counted", "home")))
    print()
    em, kind = {}, {}
    for part in parts:
        em[part] = {who: {} for who, _ in READERS}
        kind[part] = {who: {} for who, _ in READERS}
        print("  the questions of other people, the %s part, the exact match / F1:" % part)
        for short, name, _ in SETS:
            keys = sorted(u for u, p in probes.items() if p["cond"] == short and p["part"] == part)
            for who, _ in READERS:
                assert all(u in said[who] for u in keys), "%s has not answered all of %s, %s" % (who, short, part)
            got = {who: marks(who, keys) for who, _ in READERS}
            for who in got:
                em[part][who][short] = pct(got[who][:, 0])
                kind[part][who][short] = pct([thing(said[who][u]["answer"]) == thing(gold[u][0]) for u in keys])
            print("    %-22s %4d questions: %s; %s; %s" % (
                name + ":", len(keys),
                "; ".join("%s %5.1f / %5.1f" % (who, pct(got[who][:, 0]), pct(got[who][:, 1])) for who, _ in READERS),
                split(got, "counted", "home"), split(got, "given", "home")))
        print("    in the middle of the five sets: %s" % "; ".join(
            "%s %.1f" % (who, middle(em[part][who])) for who, _ in READERS))
        print("    the answer is a thing of the kind of the answer people gave (a number, a name, a common word), "
              "per cent of the questions: %s" % "; ".join("%s: %s" % (NAME[s], ", ".join(
                  "%s %.1f" % (who, kind[part][who][s]) for who, _ in READERS)) for s in FIVE))
        print()
    if args.trial:
        print("  a trial: the readers with words were taught a few blocks, only the dev parts are read; no rule is "
              "read")
        return
    for who in ("blind", "home"):
        if same[who][0] < 0.99 * same[who][1]:
            print("  the states of this stage are not the states of stage 199 (%s): no rule is read" % who)
            sys.exit(1)
    t = em["test"]
    gain = middle(t["counted"]) - middle(t["home"])
    print("  W: words at the input of the reader %s (the middle of the five sets, the test part: counted %.1f %% "
          "against %.1f %% of home, %+.1f points; blind %.1f %%; %.1f and more is to lift, %.1f and less is not "
          "to)" % ("lift the reading of the questions of other people" if gain >= LIFTS else (
              "do not lift the reading of the questions of other people" if gain <= NOTHING else
              "lift the reading of the questions of other people a little"),
              middle(t["counted"]), middle(t["home"]), gain, middle(t["blind"]), LIFTS, NOTHING))
    gain = t["counted"][RULE_SET] - t["home"][RULE_SET]
    print("  R: where the kind of the thing asked for decides most, words at the input %s (%s, the test part: "
          "counted %.1f %% against %.1f %% of home, %+.1f points; blind %.1f %%; %.1f and more is to lift, %.1f and "
          "less is not to)" % ("lift the answer" if gain >= LIFTS else (
              "do not lift the answer" if gain <= NOTHING else "lift the answer a little"),
              NAME[RULE_SET], t["counted"][RULE_SET], t["home"][RULE_SET], gain, t["blind"][RULE_SET], LIFTS,
              NOTHING))
    loss = alone["test"]["counted"] - alone["test"]["home"]
    print("  H: the reader with words %s (the test half of the questions of SQuAD alone under their pages: %.1f %% "
          "against %.1f %% of home, %+.1f; blind %.1f %%; a loss of %.1f and more is to pay)" % (
              "pays with the questions of SQuAD" if loss <= -PAYS else "keeps the questions of SQuAD",
              alone["test"]["counted"], alone["test"]["home"], loss, alone["test"]["blind"], PAYS))
    more = middle(t["given"]) - middle(t["counted"])
    print("  G: vectors taught on a large text give the reader %s (the middle of the five sets, the test part: "
          "given %.1f %% against %.1f %% of counted, %+.1f points; the threshold is %.1f)" % (
              "more than the counted ones" if more >= MORE else (
                  "less than the counted ones" if more <= -MORE else "as much as the counted ones"),
              middle(t["given"]), middle(t["counted"]), more, MORE))
    print("  for reading: a set by a set, counted against home: %s; given against home: %s; home against blind: "
          "%s" % (", ".join("%s %+.1f" % (NAME[s], t["counted"][s] - t["home"][s]) for s in FIVE),
                  ", ".join("%s %+.1f" % (NAME[s], t["given"][s] - t["home"][s]) for s in FIVE),
                  ", ".join("%s %+.1f" % (NAME[s], t["home"][s] - t["blind"][s]) for s in FIVE)))
    print("  for reading: at home, the test half: given %.1f %% (%+.1f to home)" % (
        alone["test"]["given"], alone["test"]["given"] - alone["test"]["home"]))
    print("  for reading: of what it answers at home a reader keeps on the five sets: %s; the reference of stage "
          "188 (GPT-2 small taught on SQuAD only) kept %.2f of its %.1f %%: %s, %.1f in the middle" % (
              ", ".join("%s %.2f" % (who, middle(t[who]) / alone["test"][who]) for who, _ in READERS),
              middle(REFERENCE) / HOME_REFERENCE, HOME_REFERENCE,
              ", ".join("%s %.1f" % (NAME[s], REFERENCE[s]) for s in FIVE), middle(REFERENCE)))


if __name__ == "__main__":
    main()
