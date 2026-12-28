"""Stage 194, a look after the run (the dev half only, no rule): how many pages to read -- a law by the
reader's own sureness.

    python sure194.py --answers data/answers/pair.jsonl --base ../stage182/data/answers/pair.jsonl \
        --gold ../stage175/data/gold.json

The reader of stage 182 has answered every question from the first 1, 3, 5 and 10 pages found; the answers are kept
with the logarithm of the probability of the answer (logp) and of "no answer" (none).  A law reads one page and
keeps its answer when the reader is sure of it, else reads on.  Only the dev half is read here.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage175"))
from span175 import scores_of  # noqa: E402

MANY = ("1", "3", "5", "10")
SHARES = (0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)


def rows_of(path, part):
    with open(path) as fh:
        return {str(r["uuid"]): r for r in map(json.loads, fh) if r["part"] == part}


def pct(v):
    return 100.0 * float(np.mean(v)) if len(v) else float("nan")


def table(rows, keys, gold):
    out = {}
    for many in MANY:
        out["em", many] = np.array([scores_of(rows[k][many]["answer"], gold[k])[0] for k in keys], dtype=np.float64)
        out["logp", many] = np.array([rows[k][many]["logp"] for k in keys])
        out["none", many] = np.array([rows[k][many]["none"] for k in keys])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--gold", required=True)
    args = ap.parse_args()
    with open(args.gold) as fh:
        gold = json.load(fh)
    part = "dev"
    for name, path in (("the new search", args.answers), ("the words alone", args.base)):
        rows = rows_of(path, part)
        keys = sorted(rows)
        t = table(rows, keys, gold)
        print("%s, the %s half, %d questions; flat: %s" % (name, part, len(keys), ", ".join(
            "%s pages %.1f %%" % (m, pct(t["em", m])) for m in MANY)))
        for what, sure in (("logp of the answer", t["logp", "1"]), ("minus logp of no answer", -t["none", "1"]),
                           ("logp of the answer minus logp of no answer", t["logp", "1"] - t["none", "1"])):
            for later in ("3", "10"):
                line = []
                for share in SHARES:
                    if share == 0.0:
                        keep = np.zeros(len(keys), dtype=bool)
                    else:
                        keep = sure >= np.quantile(sure, 1.0 - share)
                    em = np.where(keep, t["em", "1"], t["em", later])
                    line.append("%.0f%%: %.1f" % (100 * share, pct(em)))
                print("  one page kept for the surest share by %s, else %s pages: %s" % (
                    what, later, "; ".join(line)))
        sure = t["logp", "1"]
        for share in (0.5, 0.6, 0.7):
            keep = sure >= np.quantile(sure, 1.0 - share)
            for share3 in (0.0, 0.3, 0.5, 0.7):
                s3 = t["logp", "3"]
                rest = ~keep
                if share3 == 0.0:
                    keep3 = np.zeros(len(keys), dtype=bool)
                else:
                    keep3 = rest & (s3 >= np.quantile(s3[rest], 1.0 - share3))
                em = np.where(keep, t["em", "1"], np.where(keep3, t["em", "3"], t["em", "10"]))
                pages = np.where(keep, 1, np.where(keep3, 3, 10))
                print("  three steps: one page for the surest %.0f %%, three for the surest %.0f %% of the rest, "
                      "else ten: %.1f %% (%.2f pages a question)" % (
                          100 * share, 100 * share3, pct(em), pages.mean()))
        print("  the surest by logp, one page: " + "; ".join(
            "%.0f%%: right %.1f (three pages there %.1f)" % (
                100 * s, pct(t["em", "1"][sure >= np.quantile(sure, 1.0 - s)]),
                pct(t["em", "3"][sure >= np.quantile(sure, 1.0 - s)])) for s in (0.2, 0.4, 0.6, 0.8)))
    print("SURE194 done")


if __name__ == "__main__":
    main()
