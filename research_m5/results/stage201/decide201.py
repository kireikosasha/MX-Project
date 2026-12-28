"""Stage 201: the decision.  The judges of kind201.py said the kind of the answer from the question alone; here
their shares of right kinds are set side by side, set by set, next to the share of the answers of the device and of
the reference (GPT-2 small of stage 188) that are things of the kind people answered with.

    python decide201.py --results DIR --device PATTERN --reference PATTERN --gold gold.json [--trial]

DIR holds school.json, counted-SIZE.json and given.json (the ones that are there are read); PATTERN is a file of
kept answers with {} in the place of o1 and o2.  --trial: the dev part only, no rule is read.

The rules, on the test part of RelationExtraction, the mean of the seeds:
  V  counted (the largest library) minus school: +5.0 and more -- the counted vectors carry the kind of a thing;
     +2.0 and less -- they do not; between -- they carry a little;
  G  given minus counted: +5.0 and more -- vectors taught on a large text carry more; +2.0 and less -- no more;
     between -- a little more.
"""
import argparse
import collections
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage199"))
from kinds199 import thing  # noqa: E402

KINDS = ("number", "name", "common")
CARRY, NOT = 5.0, 2.0
RULE_SET = "RelationExtraction"


def chance(a, b):
    """how often a split at least as uneven comes of a fair coin"""
    n, k = a + b, min(a, b)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--device", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--trial", action="store_true")
    args = ap.parse_args()
    found = {}
    for name in sorted(os.listdir(args.results)):
        if name.endswith(".json"):
            with open(os.path.join(args.results, name)) as fh:
                found[name[:-5]] = json.load(fh)
    assert "school" in found, "the judge of the school alone is not there"
    counted = sorted(n for n in found if n.startswith("counted-"))
    order = ["school"] + counted + (["given"] if "given" in found else [])
    asked = found["school"]["asked"]
    for name in order:
        assert [a["uuid"] for a in found[name]["asked"]] == [a["uuid"] for a in asked], name
    with open(args.gold) as fh:
        gold = json.load(fh)
    kept = {}
    for who, pattern in (("device", args.device), ("reference", args.reference)):
        kept[who] = {}
        for k in ("o1", "o2"):
            with open(pattern.replace("{}", k)) as fh:
                for line in fh:
                    r = json.loads(line)
                    kept[who][r["uuid"]] = r["answer"]

    print("Stage 201: is the kind of thing a question asks for in the vectors of words counted from the library")
    print()
    for name in order:
        f = found[name]
        print("  %-13s %s; the kind is right at home (the questions of the school kept for the check): %s" % (
            name, "vectors %s" % f["vectors"] if f["vectors"] else "the words of the school only",
            ", ".join("%.1f %%" % s["home"] for s in f["seeds"])))
    print()

    def share(name, rows):
        """the mean over the seeds of the share of right kinds, and the shares"""
        each = [100 * sum(int(s["said"][i] == asked[i]["kind"]) for i in rows) / len(rows)
                for s in found[name]["seeds"]]
        return sum(each) / len(each), each

    rule = {}
    for part in (("dev",) if args.trial else ("dev", "test")):
        sets = collections.OrderedDict()
        for i, a in enumerate(asked):
            if a["part"] == part:
                sets.setdefault(a["set"], []).append(i)
        if not sets:
            continue
        print("  the %s part: the kind of the answer people gave is said right, per cent of the questions" % part)
        middle = collections.defaultdict(list)
        for title, rows in sets.items():
            n = len(rows)
            most = collections.Counter(asked[i]["kind"] for i in rows).most_common(1)[0]
            line = "    %-22s %4d questions; always %s: %.1f" % (title + ":", n, KINDS[most[0]], 100 * most[1] / n)
            for name in order:
                mean, each = share(name, rows)
                middle[name].append(mean)
                line += "; %s %.1f (%s)" % (name, mean, ", ".join("%.1f" % e for e in each))
                if part == "test" and title == RULE_SET:
                    rule[name] = mean
            for who in ("device", "reference"):
                have = [i for i in rows if asked[i]["uuid"] in kept[who]]
                same = sum(int(KINDS.index(thing(kept[who][asked[i]["uuid"]])) == asked[i]["kind"]) for i in have)
                line += "; the answers of the %s are of that kind at %.1f" % (who, 100 * same / max(len(have), 1))
            print(line)
            if title == RULE_SET and counted:
                a = found[counted[-1]]["seeds"][0]["said"]
                b = found["school"]["seeds"][0]["said"]
                only_a = sum(int(a[i] == asked[i]["kind"] and b[i] != asked[i]["kind"]) for i in rows)
                only_b = sum(int(b[i] == asked[i]["kind"] and a[i] != asked[i]["kind"]) for i in rows)
                print("      the first seed, %s against school: only %s right %d, only school %d (such a split by "
                      "chance: %.3f)" % (counted[-1], counted[-1], only_a, only_b, chance(only_a, only_b)))
        print("    in the middle of the %d sets: %s" % (len(sets), "; ".join(
            "%s %.1f" % (name, sum(middle[name]) / len(middle[name])) for name in order)))
        print()
    if args.trial:
        print("  a trial: no rule is read")
        return
    if not counted or RULE_SET not in {a["set"] for a in asked if a["part"] == "test"}:
        print("  V: not read (no counted vectors or no questions of %s in the test part)" % RULE_SET)
        return
    big = counted[-1]
    d = rule[big] - rule["school"]
    print("  V: the counted vectors %s (%s, the test part: %s %.1f %% against %.1f %% with the words of the school "
          "only; %+.1f points; %.1f and more is to carry, %.1f and less is not to)" % (
              "carry the kind of a thing" if d >= CARRY else "do not carry the kind of a thing" if d <= NOT
              else "carry a little of the kind of a thing", RULE_SET, big, rule[big], rule["school"], d, CARRY, NOT))
    if "given" in rule:
        g = rule["given"] - rule[big]
        print("  G: vectors taught on a large text carry %s (%s, the test part: given %.1f %% against %.1f %% of %s; "
              "%+.1f points; %.1f and more is more, %.1f and less is no more)" % (
                  "more" if g >= CARRY else "no more" if g <= NOT else "a little more", RULE_SET, rule["given"],
                  rule[big], big, g, CARRY, NOT))
    else:
        print("  G: not read (the given vectors are not there)")
    if len(counted) > 1:
        print("  for reading: the library grows: %s" % ", ".join("%s %.1f %%" % (n, rule[n]) for n in counted))


if __name__ == "__main__":
    main()
