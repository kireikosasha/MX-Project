"""Stage 192: how much the readers differ.  Nothing is taught and nothing is read anew: the answers readers left on
the same questions are compared in pairs (the same answer, both exact, one of the two exact, the surer of the two:
the answer with the greater logarithm of its share) and all together (the surest; the answer with the greatest sum
of shares over the readers; any of them exact).

    python pairs192.py --gold gold.json --part dev --answers blind=blind.alone.jsonl deep=deep.alone.jsonl ...
"""
import argparse
import itertools
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage175"))
import span175  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--part", required=True, choices=("dev", "test"))
    ap.add_argument("--name", default="")
    ap.add_argument("--answers", nargs="+", required=True, help="NAME=answers.jsonl, two readers or more")
    args = ap.parse_args()
    gold = json.load(open(args.gold))
    got = {}
    for spec in args.answers:
        name, path = spec.split("=", 1)
        rows = [json.loads(line) for line in open(path)]
        got[name] = {r["uuid"]: r for r in rows if r["part"] == args.part}
    ids = sorted(set.intersection(*(set(g) for g in got.values())))
    assert all(len(g) == len(ids) for g in got.values()), "the readers answered different questions"
    n = len(ids)
    em = {name: {u: span175.scores_of(g[u]["answer"], gold[u])[0] for u in ids} for name, g in got.items()}
    print("PAIRS192 %s, the %s half, %d questions: %s" % (args.name, args.part, n, ", ".join(
        "%s %.1f %%" % (name, 100 * sum(e.values()) / n) for name, e in em.items())))
    logp = all("logp" in g[u] for g in got.values() for u in ids)
    for a, b in itertools.combinations(got, 2):
        same = sum(span175.norm(got[a][u]["answer"]) == span175.norm(got[b][u]["answer"]) for u in ids)
        both = sum(em[a][u] and em[b][u] for u in ids)
        one = sum(em[a][u] or em[b][u] for u in ids)
        line = "  %-7s %-7s the same answer %5.1f %%, both exact %5.1f %%, one of the two %5.1f %%" % (
            a, b, 100 * same / n, 100 * both / n, 100 * one / n)
        if logp:
            surer = sum(em[a][u] if got[a][u]["logp"] >= got[b][u]["logp"] else em[b][u] for u in ids)
            line += ", the surer of the two %5.1f %%" % (100 * surer / n)
        print(line)
    names = list(got)
    anyone = sum(any(em[m][u] for m in names) for u in ids)
    line = "  all %d readers: any of them %5.1f %%" % (len(names), 100 * anyone / n)
    if logp:
        surest = sum(max((got[m][u]["logp"], em[m][u]) for m in names)[1] for u in ids)
        votes = 0
        for u in ids:
            tally = {}
            for m in names:
                k = span175.norm(got[m][u]["answer"])
                tally[k] = tally.get(k, 0.0) + math.exp(got[m][u]["logp"])
            top = max(tally, key=tally.get)
            votes += any(span175.norm(g) == top for g in gold[u])
        line += ", the surest %5.1f %%, the answer with the greatest sum of shares %5.1f %%" % (
            100 * surest / n, 100 * votes / n)
    print(line)


if __name__ == "__main__":
    main()
