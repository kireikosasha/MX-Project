"""Stage 210: the decision.  A skill is a file: the reader of the device (blind of stage 177, taught on the questions
of SQuAD only) was taught further on the first K questions of the training file of one other set and of nothing
else (tune210.py) -- NaturalQuestionsShort (nq-K) and HotpotQA (hotpot-K), K = 16, 64, 256, 1024 and all the
questions of the school text (all).  The readers answer over the states the cell keeps in this stage:

    blind                 the reader as it is: alone8 and the two texts of stage 188
    nq-K, hotpot-K        a reader of one kind: the text with the test questions of its own set
    nq-all, hotpot-all    also alone8 and the other text: what a reader of one kind forgets, and the route

The route: the device holds three readers (blind, nq-all, hotpot-all), every one answers the question, and the
answer of the reader that is the most sure of its answer (the largest logp) is given; no weight is taught for it.
Next to them stands mixed of stage 199: one reader taught further on SQuAD and three other sets together.  An
answer is scored by the rules of SQuAD against every answer of the list of its question.

    python decide210.py --answers data/answers --logs logs --probes other-probes-1.jsonl other-probes-2.jsonl
                        --gold-other gold.json --gold gold.json --was ANSWERS188 --was-alone blind.alone.jsonl
                        --mixed ANSWERS199 [--trial]

--trial: the readers of the trial, the dev half of alone8 only; no rule is read.
"""
import argparse
import json
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.environ.get("MX_RESULTS") or os.path.join(HERE, ".."), "stage188"))
from decide188 import SETS, pct, rows, scores_of  # noqa: E402  (it puts stage 175 on the path)

LEARNT, HALF, WORSE, PAYS = 3.0, 0.5, 2.0, 2.0
OWN = (("nq", "o1"), ("hotpot", "o2"))  # a set with a skill and the text its test questions stand in
OTHER = ("re", "drop", "bio")            # no reader of the device has seen a question of these sets
FIVE = tuple(short for short, _, _ in SETS)
NAME = {short: name for short, name, _ in SETS}
NAME["alone"] = "SQuAD alone (home)"
HOLDS = ("blind", "nq-all", "hotpot-all")  # the readers the device with the route holds


def chance(a, b):
    """How often a split at least as uneven as a against b comes by chance when both sides are equally likely
    (whole numbers all the way)."""
    n, k = a + b, min(a, b)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def size_of(name):
    tail = name.split("-")[-1]
    return float("inf") if tail == "all" else int(tail)


def school(logs, name):
    path = os.path.join(logs, "tune-%s.log" % name)
    if not os.path.exists(path):
        return
    with open(path) as fh:
        lines = fh.read().split("\n")
    for line in lines:
        m = re.match(r"TUNE210 on .*? is taught further on (.*?); the \d+ answers", line)
        if m:
            print("  the school of %s: %s" % (name, m.group(1)))
        elif line.startswith("epoch "):
            print("    %s" % re.sub(r" \(\d+ s\)$", "", line))
        m = re.match(r"TUNE210 done: (.*?); the weights .*?, (a file of \d+ bytes)", line)
        if m:
            print("    %s, %s" % (m.group(1), m.group(2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True, help="the folder with NAME.alone.jsonl, NAME.o1.jsonl, NAME.o2.jsonl")
    ap.add_argument("--logs", required=True)
    ap.add_argument("--probes", nargs="+", required=True, help="the probes of the two texts of stage 188")
    ap.add_argument("--gold-other", required=True, help="the answers of the five sets (text188.py)")
    ap.add_argument("--gold", required=True, help="the answers people gave to the questions of SQuAD (gold175.py)")
    ap.add_argument("--was", required=True, help="the folder with the answers blind gave in stage 188")
    ap.add_argument("--was-alone", required=True, help="the answers blind gave to alone8 in stage 177")
    ap.add_argument("--mixed", default="", help="the folder with mixed.alone.jsonl, mixed.o1.jsonl, mixed.o2.jsonl")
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
    said = {}
    for f in sorted(os.listdir(args.answers)):
        m = re.match(r"(blind|(?:nq|hotpot)-(?:\d+|all))\.(alone|o1|o2)\.jsonl$", f)
        if not m:
            continue
        who = said.setdefault(m.group(1), {})
        for a in rows(os.path.join(args.answers, f)):
            assert a["uuid"] not in who, (f, a["uuid"])
            who[a["uuid"]] = a
    if args.mixed and all(os.path.exists(os.path.join(args.mixed, "mixed.%s.jsonl" % t))
                          for t in ("alone", "o1", "o2")):
        said["mixed"] = {}
        for t in ("alone", "o1", "o2"):
            for a in rows(os.path.join(args.mixed, "mixed.%s.jsonl" % t)):
                said["mixed"][a["uuid"]] = a
    skills = {short: sorted((w for w in said if w.startswith(short + "-")), key=size_of) for short, _ in OWN}

    def marks(who, keys):
        return np.array([scores_of(said[who][u]["answer"], gold[u]) for u in keys]).reshape(-1, 2)

    def split(a, b):
        only, lost = int((a * (1 - b)).sum()), int(((1 - a) * b).sum())
        return "both right %d, only the first %d, only the second %d (such a split by chance: %.3f)" % (
            int((a * b).sum()), only, lost, chance(only, lost))

    print("Stage 210: a skill is a file -- the reader of the device (340 722 weights, taught on SQuAD only) is "
          "taught further on the first K questions of one other set, and the device holds such readers side by side")
    print()
    for short, _ in OWN:
        for who in skills[short]:
            school(args.logs, who)
    print()
    home = {}
    for part in ("dev", "test"):
        keys = sorted(u for u, a in said["blind"].items() if a["cond"] == "alone" and a["part"] == part)
        if not keys:
            continue
        home[part] = keys
        there = [w for w in said if all(u in said[w] for u in keys)]
        print("  at home (the questions of SQuAD alone under their pages), the %s half, %d questions, the exact "
              "match / F1: %s" % (part, len(keys), "; ".join("%s %.1f / %.1f" % (
                  w, pct(marks(w, keys)[:, 0]), pct(marks(w, keys)[:, 1])) for w in sorted(there, key=lambda w: (
                      w != "blind", w == "mixed", w.split("-")[0], size_of(w) if "-" in w else 0)))))
    old = {a["uuid"]: a["answer"] for a in rows(args.was_alone)}
    both = [u for u, a in said["blind"].items() if a["cond"] == "alone" and u in old]
    same = sum(said["blind"][u]["answer"] == old[u] for u in both)
    print("    the check: over the states of this stage blind gives the answer it gave in stage 177 at %d of %d "
          "questions" % (same, len(both)))
    print()
    if same < 0.99 * len(both) and not os.environ.get("MX_STANDIN"):  # MX_STANDIN: a check of the scripts only
        print("  the states of this stage are not the states of stage 177: no rule is read")
        sys.exit(1)
    if args.trial:
        print("  a trial: the readers were taught a few steps, only the dev half of alone8 is read; no rule is read")
        return
    old = {}
    for n in (1, 2):
        for a in rows(os.path.join(args.was, "blind.o%d.jsonl" % n)):
            old[a["uuid"]] = a["answer"]
    keys = [u for u in probes if u in old]
    same = sum(said["blind"].get(u, {}).get("answer") == old[u] for u in keys)
    print("  the check: over the states of this stage blind gives the answer it gave in stage 188 at %d of %d "
          "questions" % (same, len(keys)))
    if same < 0.99 * len(keys):
        print("  the states of this stage are not the states of stage 188: no rule is read")
        sys.exit(1)
    print()

    # the law of a skill: the own set of a reader against the number of questions it was taught on
    gain = {}
    for part in ("dev", "test"):
        gain[part] = {}
        print("  the law of a skill, the %s part: the exact match / F1 on the questions of the own set, and what the "
              "reader gains on blind" % part)
        for short, _ in OWN:
            keys = sorted(u for u, p in probes.items() if p["cond"] == short and p["part"] == part)
            b = marks("blind", keys)
            line = ["blind %.1f / %.1f" % (pct(b[:, 0]), pct(b[:, 1]))]
            for who in skills[short]:
                if not all(u in said[who] for u in keys):
                    continue
                m = marks(who, keys)
                gain[part].setdefault(who.split("-")[1], {})[short] = pct(m[:, 0]) - pct(b[:, 0])
                line.append("%s %.1f / %.1f (%+.1f)" % (who, pct(m[:, 0]), pct(m[:, 1]), pct(m[:, 0]) - pct(b[:, 0])))
            if "mixed" in said:
                m = marks("mixed", keys)
                line.append("mixed of stage 199 %.1f / %.1f (%+.1f)" % (
                    pct(m[:, 0]), pct(m[:, 1]), pct(m[:, 0]) - pct(b[:, 0])))
            print("    %-22s %4d questions: %s" % (NAME[short] + ":", len(keys), "; ".join(line)))
            last = skills[short][-1]
            print("    %-22s %s against blind: %s" % ("", last, split(marks(last, keys)[:, 0], b[:, 0])))
        sizes = [k for k in gain[part] if len(gain[part][k]) == len(OWN)]
        mid = {k: float(np.mean(list(gain[part][k].values()))) for k in sizes}
        print("    in the middle of the two sets a reader of one kind gains: %s%s" % (
            ", ".join("K = %s: %+.1f" % (k, mid[k]) for k in sizes),
            "; of the gain of all the questions: %s" % ", ".join(
                "K = %s: %.2f" % (k, mid[k] / mid["all"]) for k in sizes if k != "all")
            if mid.get("all", 0) > 0 else ""))
        gain[part]["middle"] = mid
        print()
    mid = gain["test"]["middle"]
    if mid["all"] < LEARNT:
        print("  K: not read: a reader taught on all the questions of a school text gains %+.1f points on its own "
              "set in the middle of the two sets, less than %.1f -- the skill was not learnt" % (mid["all"], LEARNT))
    else:
        few, many = mid["256"] / mid["all"], mid["1024"] / mid["all"]
        print("  K: a kind of questions %s (the middle of the two sets, the test parts: 256 questions give %+.1f "
              "points on blind, %.2f of the %+.1f points that all the questions of a school text give; 1024 "
              "questions give %+.1f, %.2f; a half at 256 is hundreds, less than a half at 1024 is thousands)" % (
                  "is learnt from hundreds of examples" if few >= HALF else (
                      "needs thousands of examples" if many < HALF else "needs about a thousand examples"),
                  mid["256"], few, mid["all"], mid["1024"], many))

    # the readers of one kind against the one reader of the school of several sets; the route
    em, f1, went = {}, {}, {}
    who_all = [w for w in HOLDS + ("mixed",) if w in said]

    def of_part(cond, part):
        if cond == "alone":
            return home[part]
        return sorted(u for u, p in probes.items() if p["cond"] == cond and p["part"] == part)

    # for reading: the same route with a number added to the logp of every reader of one kind; the two numbers are
    # the pair that answers the dev parts of the home and of the two sets best (every part with the same weight)
    fit = []
    for cond in ("alone",) + tuple(short for short, _ in OWN):
        keys = of_part(cond, "dev")
        fit.append((np.array([[said[w][u]["logp"] for w in HOLDS] for u in keys]),
                    np.stack([marks(w, keys)[:, 0] for w in HOLDS])))
    grid = np.arange(-4.0, 4.01, 0.25)
    fitted = (-1.0, 0.0, 0.0)
    for a in grid:
        for b in grid:
            add = np.array([0.0, a, b])
            score = float(np.mean([right[(sure + add).argmax(1), np.arange(len(sure))].mean()
                                   for sure, right in fit]))
            smaller = abs(a) + abs(b) < abs(fitted[1]) + abs(fitted[2])
            if score > fitted[0] + 1e-9 or (abs(score - fitted[0]) <= 1e-9 and smaller):
                fitted = (score, float(a), float(b))
    added = np.array([0.0, fitted[1], fitted[2]])
    for cond in ("alone",) + FIVE:
        keys = of_part(cond, "test")
        got = {w: marks(w, keys) for w in who_all}
        sure = np.array([[said[w][u]["logp"] for w in HOLDS] for u in keys])
        pick = sure.argmax(1)
        routed = np.stack([got[w] for w in HOLDS])[pick, np.arange(len(keys))]
        best = dict(OWN).get(cond)
        known = got[cond + "-all"] if best else got["blind"]
        got["route"], got["known"] = routed, known
        got["fitted"] = np.stack([got[w] for w in HOLDS])[(sure + added).argmax(1), np.arange(len(keys))]
        em[cond] = {w: pct(m[:, 0]) for w, m in got.items()}
        f1[cond] = {w: pct(m[:, 1]) for w, m in got.items()}
        went[cond] = [100 * float((pick == i).mean()) for i in range(len(HOLDS))]
    cols = list(HOLDS) + ["route", "known"] + (["mixed"] if "mixed" in said else [])
    print()
    print("  the test parts, the exact match: every reader the device holds; route -- the answer of the reader that "
          "is the most sure; known -- the reader of the set when the set is known (blind where there is none); mixed "
          "-- the one reader of stage 199; then what part of the questions the route gives to every reader")
    print("    %-24s %s    %s" % ("", "  ".join("%10s" % c for c in cols), "  ".join("%10s" % w for w in HOLDS)))
    for cond in ("alone",) + FIVE:
        print("    %-24s %s    %s" % (NAME[cond] + ":", "  ".join("%10.1f" % em[cond][c] for c in cols),
                                      "  ".join("%9.0f%%" % v for v in went[cond])))
    own = [short for short, _ in OWN]

    def middle(who, shorts):
        return float(np.mean([em[s][who] for s in shorts]))

    for label, shorts in (("the two sets with a skill", own), ("the three sets with no skill", OTHER),
                          ("the five sets", FIVE)):
        print("    in the middle of %-28s %s" % (label + ":", "  ".join("%10.1f" % middle(c, shorts) for c in cols)))
    print()
    if "mixed" in said:
        gap = middle("known", own) - middle("mixed", own)
        print("  E: a reader of one kind is %s the one reader of a school of several sets (the two sets, the test "
              "parts: the readers of one kind %.1f %% in the middle, mixed of stage 199 %.1f %%, %+.1f; a loss of "
              "%.1f and more is to be worse)" % ("worse than" if gap <= -WORSE else "not worse than",
                                               middle("known", own), middle("mixed", own), gap, WORSE))
    else:
        print("  E: not read (the answers of mixed of stage 199 are not there)")
    loss = em["alone"]["route"] - em["alone"]["blind"]
    gap = middle("route", own) - middle("known", own)
    kept, found = loss > -PAYS, gap > -PAYS
    print("  R: %s (at home the device with the route answers %.1f %% against %.1f %% of blind alone, %+.1f: %s; on "
          "the two sets with a skill it answers %.1f %% in the middle against %.1f %% of the reader of the set, "
          "%+.1f: %s; a loss of %.1f and more is to pay)" % (
              "the skills add up as files" if kept and found else (
                  "the skills do not add up as files: the route does not find the skill and pays with the home"
                  if not kept and not found else (
                      "the skills do not add up as files: the route pays with the home" if not kept else
                      "the skills do not add up as files: the route does not find the skill")),
              em["alone"]["route"], em["alone"]["blind"], loss, "the home is kept" if kept else "the home pays",
              middle("route", own), middle("known", own), gap,
              "the route finds the skill" if found else "the route does not find the skill", PAYS))
    print("  for reading: the three sets no reader has seen, the route against blind: %s; in the middle %.1f %% "
          "against %.1f %%" % (", ".join("%s %+.1f" % (NAME[s], em[s]["route"] - em[s]["blind"]) for s in OTHER),
                             middle("route", OTHER), middle("blind", OTHER)))
    print("  for reading: what a reader of one kind forgets of the home (the test half): %s; blind %.1f %%" % (
        ", ".join("%s %.1f %% (%+.1f)" % (w, em["alone"][w], em["alone"][w] - em["alone"]["blind"])
                  for w in HOLDS[1:]), em["alone"]["blind"]))
    print("  for reading: a reader of one kind on the set of the other kind: nq-all on %s %.1f %% (blind %.1f %%), "
          "hotpot-all on %s %.1f %% (blind %.1f %%)" % (
              NAME["hotpot"], em["hotpot"]["nq-all"], em["hotpot"]["blind"], NAME["nq"], em["nq"]["hotpot-all"],
              em["nq"]["blind"]))
    line = "the device with the route: at home %.1f %%, the five sets %.1f %% in the middle, it keeps %.2f" % (
        em["alone"]["route"], middle("route", FIVE), middle("route", FIVE) / em["alone"]["route"])
    line += "; blind alone: %.1f %%, %.1f %%, %.2f" % (
        em["alone"]["blind"], middle("blind", FIVE), middle("blind", FIVE) / em["alone"]["blind"])
    if "mixed" in said:
        line += "; mixed of stage 199: %.1f %%, %.1f %%, %.2f" % (
            em["alone"]["mixed"], middle("mixed", FIVE), middle("mixed", FIVE) / em["alone"]["mixed"])
    print("  for reading: %s" % line)
    print("  for reading: the route with a number added to the logp of a reader of one kind (nq-all %+.2f, "
          "hotpot-all %+.2f: the pair that answers the dev parts of the home and of the two sets best, %.1f %% in "
          "their middle): at home %.1f %%, the two sets with a skill %.1f %% in the middle (%s), the three sets "
          "with no skill %.1f %%, the five sets %.1f %%" % (
              fitted[1], fitted[2], 100 * fitted[0], em["alone"]["fitted"], middle("fitted", own),
              ", ".join("%s %.1f" % (NAME[s], em[s]["fitted"]) for s in own), middle("fitted", OTHER),
              middle("fitted", FIVE)))
    print("  for reading: F1 with the route: %s" % ", ".join(
        "%s %.1f (blind %.1f)" % (NAME[c], f1[c]["route"], f1[c]["blind"]) for c in ("alone",) + FIVE))


if __name__ == "__main__":
    main()
