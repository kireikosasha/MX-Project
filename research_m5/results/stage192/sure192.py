"""Stage 192: does the reader know when it is right?  Nothing is read anew: the answers a reader left are put in the
order of the logarithm of the share it gave its answer, the surest first, and the exact match is counted among the
first tenth, quarter, half, three quarters and all of them.

    python sure192.py --gold gold.json --name alone --answers blind.alone.jsonl
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage175"))
import span175  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--answers", required=True)
    args = ap.parse_args()
    gold = json.load(open(args.gold))
    for part in ("dev", "test"):
        rows = [r for r in map(json.loads, open(args.answers)) if r["part"] == part]
        rows.sort(key=lambda r: -r["logp"])
        em = [span175.scores_of(r["answer"], gold[r["uuid"]])[0] for r in rows]
        n = len(rows)
        out = []
        for share in (0.1, 0.25, 0.5, 0.75, 1.0):
            k = int(round(share * n))
            out.append("%d %%: %.1f %% (the logarithm of the share over %.2f)" % (
                100 * share, 100 * sum(em[:k]) / k, rows[k - 1]["logp"]))
        print("SURE192 %s, the %s half, %d questions; the surest answers first, exact among the first %s" % (
            args.name, part, n, "; ".join(out)))


if __name__ == "__main__":
    main()
