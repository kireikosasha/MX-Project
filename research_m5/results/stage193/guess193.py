"""Stage 193, a guess before the run, the dev half only: what the device without the pointers would give on the
pages of the new search, counted from the answers it has given already -- on sole8 where the page stays, on alone8
(the question alone under its own paragraph) where the new page is the paragraph of the question.  Where the new
page is another one nothing is known.  Nothing is read anew.

    python guess193.py --probes seek-probes.jsonl --sole blind.sole.jsonl --alone blind.alone.jsonl --gold gold.json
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
    ap.add_argument("--probes", required=True)
    ap.add_argument("--sole", required=True)
    ap.add_argument("--alone", required=True)
    ap.add_argument("--gold", required=True)
    args = ap.parse_args()
    with open(args.gold) as fh:
        gold = json.load(fh)
    with open(args.probes) as fh:
        probes = [p for p in map(json.loads, fh) if p["part"] == "dev"]

    def exact(path):
        out = {}
        with open(path) as fh:
            for r in map(json.loads, fh):
                if r["part"] == "dev":
                    out[r["uuid"]] = span175.scores_of(r["answer"], gold[r["uuid"]])[0]
        return out

    sole, alone = exact(args.sole), exact(args.alone)
    n = len(probes)
    same = [p["uuid"] for p in probes if p["same"]]
    own = [p["uuid"] for p in probes if not p["same"] and p["found"]]
    other = [p for p in probes if not p["same"] and not p["found"]]
    inside = sum(p["inside"] for p in other)
    other = [p["uuid"] for p in other]

    def share(marks, keys):
        return 100.0 * sum(marks[k] for k in keys) / max(1, len(keys))

    print("GUESS193 the dev half, %d questions: the page stays for %d (the device is exact on sole8 at %.1f %% of "
          "them); the new page is the paragraph of the question for %d (on sole8 %.1f %%, alone under their "
          "paragraph %.1f %%); another new page for %d (on sole8 %.1f %%; the answer stands in the new page for "
          "%d)" % (
              n, len(same), share(sole, same), len(own), share(sole, own), share(alone, own), len(other),
              share(sole, other), inside))
    known = sum(sole[k] for k in same) + sum(alone[k] for k in own)
    print("GUESS193 the device on sole8: %.1f %%; a guess for the pages of the new search: from %.1f %% (nothing "
          "right on the other new pages) to %.1f %% (right wherever the answer stands in the other new page)" % (
              share(sole, list(sole)), 100.0 * known / n, 100.0 * (known + inside) / n))


if __name__ == "__main__":
    main()
