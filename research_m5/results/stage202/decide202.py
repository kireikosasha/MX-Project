"""Stage 202: the decision.  The reader of the device answers the questions of the five other sets of stage 188 with
the run of words it gives the greatest share (rank202.py keeps its first runs).  Here the answer is chosen again
among the same runs with one thing the reader does not have: the crude kind of thing the question asks for (number,
name, common word; kinds199.thing).

    as it is     the first run: the answer of the reader
    true kind    the first run of the kind of the answer people gave: what a judge that is never wrong would give
    a judge      the first run of the kind a judge of stage 201 said from the question alone (three seeds vote):
                 always, or only when the three seeds say the same ("sure"); which of the two is taken is chosen by
                 the dev part (the middle of the five sets), and only the chosen one is read on the test part

    python decide202.py --runs data/runs --judges ../stage201/data/judges --probes P1 P2 --gold gold.json
                        --was ANSWERS188 --was-mixed ANSWERS199 [--trial]

The rules of README (RelationExtraction, the test part, the reader blind):
  C  true kind minus as it is: +5.0 and more -- the kind of thing is worth much to the reader; +2.0 and less --
     little; else something
  F  the judge on the vectors counted from 900 MB of the library minus as it is: +3.0 and more -- the filter by the
     kind of thing lifts the answer; +1.0 and less -- it does not; else it lifts a little
--trial: the dev part only; no rule is read.
"""
import argparse
import collections
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage188"))
sys.path.insert(0, os.path.join(HERE, "..", "stage199"))
from decide188 import SETS, chance, rows, scores_of  # noqa: E402  (it puts stage 175 on the path)
from kinds199 import thing  # noqa: E402

KINDS = ("number", "name", "common")
MUCH, LITTLE = 5.0, 2.0
LIFTS, NOTHING = 3.0, 1.0
RULE_SET, RULE_JUDGE, RULE_READER = "RelationExtraction", "counted-00900", "blind"
READERS = (("blind", "the reader of stage 177 as it is"), ("mixed", "taught further on three other sets (stage 199)"))
JUDGES = ("school", "counted-00090", "counted-00900", "given")
DEPTHS = (2, 5, 20)


def right(answer, golds):
    return scores_of(answer, golds)[0]


def of_kind(row, kind):
    """The first run of a kind; the answer as it is when no run of the kind is among those looked through."""
    return row["best"][kind][0] if kind in row["best"] else row["answer"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="the folder with READER.o1.jsonl and READER.o2.jsonl (rank202.py)")
    ap.add_argument("--judges", required=True, help="the folder with the judges of stage 201 (NAME.json)")
    ap.add_argument("--probes", nargs="+", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--was", required=True, help="the folder with the answers blind gave in stage 188")
    ap.add_argument("--was-mixed", required=True, help="the folder with the answers mixed gave in stage 199")
    ap.add_argument("--trial", action="store_true")
    args = ap.parse_args()
    with open(args.gold) as fh:
        gold = json.load(fh)
    probes = {}
    for path in args.probes:
        for p in rows(path):
            assert p["uuid"] not in probes
            probes[p["uuid"]] = p
    parts = ("dev",) if args.trial else ("dev", "test")

    print("Stage 202: the kind of the thing asked for as a filter of the answers of the reader")
    print()
    runs = {}
    for reader, what in READERS:
        was_dir = args.was if reader == "blind" else args.was_mixed
        runs[reader], same, both = {}, 0, 0
        for n in range(1, len(args.probes) + 1):
            path = os.path.join(args.runs, "%s.o%d.jsonl" % (reader, n))
            if not os.path.exists(path):
                continue
            for r in rows(path):
                assert r["uuid"] not in runs[reader] and probes[r["uuid"]]["cond"] == r["cond"]
                runs[reader][r["uuid"]] = r
            was_path = os.path.join(was_dir, "%s.o%d.jsonl" % (reader, n))
            if os.path.exists(was_path):
                for a in rows(was_path):
                    if a["uuid"] in runs[reader]:
                        both += 1
                        same += int(a["answer"] == runs[reader][a["uuid"]]["answer"])
        if not runs[reader]:
            del runs[reader]
            continue
        print("  %-5s %s: the runs of %d questions; the first run is the answer kept before at %d of %d" % (
            reader, what, len(runs[reader]), same, both))
    assert RULE_READER in runs, "the runs of the reader of the rules are not there"

    votes = {}
    for name in JUDGES:
        path = os.path.join(args.judges, name + ".json")
        if not os.path.exists(path):
            continue
        with open(path) as fh:
            j = json.load(fh)
        votes[name] = {}
        for i, a in enumerate(j["asked"]):
            said = [s["said"][i] for s in j["seeds"]]
            most = collections.Counter(said).most_common(1)[0]
            kind = most[0] if most[1] > 1 or len(said) == 1 else said[0]
            votes[name][a["uuid"]] = (KINDS[kind], len(set(said)) == 1)
        print("  the judge %-13s %d seeds, %d questions" % (name + ":", len(j["seeds"]), len(votes[name])))
    print()

    def ways(reader, uuid):
        """Every way of answering a question: its name and the answer."""
        row = runs[reader][uuid]
        out = {"as it is": row["answer"], "true kind": of_kind(row, thing(gold[uuid][0]))}
        for name in votes:
            kind, sure = votes[name].get(uuid, (None, False))
            out[name + " always"] = of_kind(row, kind) if kind else row["answer"]
            out[name + " sure"] = of_kind(row, kind) if kind and sure else row["answer"]
        return out

    em = {}      # (reader, part, set, way) -> the exact match, per cent
    deep = {}    # (reader, part, set, depth) -> people's answer is among the first strings, per cent
    split = {}   # (reader, part, set, way) -> (only the way right, only as it is right, changed)
    for reader in runs:
        for part in parts:
            for short, title, _ in SETS:
                ids = [u for u, r in runs[reader].items() if r["part"] == part and probes[u]["relation"] == title]
                if not ids:
                    continue
                got = collections.defaultdict(list)
                for u in ids:
                    row = runs[reader][u]
                    for way, answer in ways(reader, u).items():
                        got[way].append((right(answer, gold[u]), answer != row["answer"]))
                    for d in DEPTHS:
                        deep.setdefault((reader, part, short, d), []).append(
                            float(any(right(s, gold[u]) for s, _ in row["top"][:d])))
                base = [g[0] for g in got["as it is"]]
                for way, marks in got.items():
                    em[reader, part, short, way] = 100.0 * float(np.mean([m[0] for m in marks]))
                    split[reader, part, short, way] = (
                        sum(int(m[0] > b) for m, b in zip(marks, base)),
                        sum(int(m[0] < b) for m, b in zip(marks, base)), sum(int(m[1]) for m in marks), len(marks))
                for d in DEPTHS:
                    deep[reader, part, short, d] = 100.0 * float(np.mean(deep[reader, part, short, d]))

    def middle(reader, part, way):
        have = [em[reader, part, s, way] for s, _, _ in SETS if (reader, part, s, way) in em]
        return float(np.mean(have)) if have else float("nan")

    chosen = {}  # (reader, judge) -> "always" or "sure", by the dev part
    for reader in runs:
        for name in votes:
            a, s = middle(reader, "dev", name + " always"), middle(reader, "dev", name + " sure")
            chosen[reader, name] = "always" if a > s else "sure"

    for reader, what in READERS:
        if reader not in runs:
            continue
        for part in parts:
            print("  %s, the %s part: the exact match, per cent" % (reader, part))
            for short, title, _ in SETS:
                if (reader, part, short, "as it is") not in em:
                    continue
                n = split[reader, part, short, "as it is"][3]
                line = "    %-22s %4d questions; as it is %.1f; people's answer among the first %s runs: %s; " \
                       "true kind %.1f" % (title + ":", n, em[reader, part, short, "as it is"],
                                           ", ".join(str(d) for d in DEPTHS),
                                           ", ".join("%.1f" % deep[reader, part, short, d] for d in DEPTHS),
                                           em[reader, part, short, "true kind"])
                print(line)
                for name in votes:
                    bits = []
                    for gate in ("always", "sure"):
                        up, down, changed, _ = split[reader, part, short, name + " " + gate]
                        bits.append("%s %.1f (the answer changes at %d: %d become right, %d wrong; such a split by "
                                    "chance: %.3f)" % (gate, em[reader, part, short, name + " " + gate], changed, up,
                                                       down, chance(up, down)))
                    print("      the judge %-13s %s" % (name + ":", "; ".join(bits)))
            line = "    in the middle of the sets: as it is %.1f; true kind %.1f" % (
                middle(reader, part, "as it is"), middle(reader, part, "true kind"))
            for name in votes:
                line += "; %s always %.1f, sure %.1f" % (
                    name, middle(reader, part, name + " always"), middle(reader, part, name + " sure"))
            print(line)
            print()
    for reader in runs:
        for name in votes:
            print("  by the dev part, the judge %s with the reader %s is taken %s" % (
                name, reader, chosen[reader, name]))
    print()
    if args.trial:
        print("  a trial: no rule is read")
        return
    short = [s for s, title, _ in SETS if title == RULE_SET][0]
    base = em[RULE_READER, "test", short, "as it is"]
    d = em[RULE_READER, "test", short, "true kind"] - base
    print("  C: %s (%s, the test part, the reader %s: the first run of the kind people answered with %.1f %%, as it "
          "is %.1f %%, %+.1f; %+.1f and more: much, %+.1f and less: little)" % (
              "the kind of thing is worth much to the reader" if d >= MUCH
              else "the kind of thing is worth little to the reader" if d <= LITTLE
              else "the kind of thing is worth something to the reader", RULE_SET, RULE_READER, base + d, base, d,
              MUCH, LITTLE))
    if RULE_JUDGE in votes:
        way = RULE_JUDGE + " " + chosen[RULE_READER, RULE_JUDGE]
        d = em[RULE_READER, "test", short, way] - base
        up, down, changed, n = split[RULE_READER, "test", short, way]
        print("  F: %s (%s, the test part, the reader %s, the judge %s taken %s: %.1f %% against %.1f %% as it is, "
              "%+.1f; the answer changes at %d of %d questions: %d become right, %d wrong, such a split by chance: "
              "%.3f; %+.1f and more: lifts, %+.1f and less: does not)" % (
                  "the filter by the kind of thing lifts the answer" if d >= LIFTS
                  else "the filter by the kind of thing does not lift the answer" if d <= NOTHING
                  else "the filter by the kind of thing lifts the answer a little", RULE_SET, RULE_READER, RULE_JUDGE,
                  chosen[RULE_READER, RULE_JUDGE], base + d, base, d, changed, n, up, down, chance(up, down), LIFTS,
                  NOTHING))
    else:
        print("  F: not read -- the judge %s is not there" % RULE_JUDGE)
    print("  for reading: the middle of the five sets, the test part")
    for reader in runs:
        line = "    %s: as it is %.1f; true kind %.1f" % (
            reader, middle(reader, "test", "as it is"), middle(reader, "test", "true kind"))
        for name in votes:
            line += "; %s (%s) %.1f" % (name, chosen[reader, name],
                                        middle(reader, "test", name + " " + chosen[reader, name]))
        print(line)


if __name__ == "__main__":
    main()
