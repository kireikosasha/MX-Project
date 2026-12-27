"""Stage 189: the decision.  The reader blind of stage 177 was taught on what the cell gives with the library of
900 MB of enwik9.  Here the cell reads the two texts of the test again with a library of 90 MB, and the same reader,
not taught again, answers.  The answers are scored by the rules of SQuAD next to the answers of stage 177.

    python decide189.py --answers data/answers --before ../stage177/data/answers --gold ../stage175/data/gold.json

--trial: the dev half only; no rule is read.
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage175"))
from span175 import scores_of  # noqa: E402

ENOUGH, NOT = 2.0, 5.0
TEXTS = (("alone", "under its own page"), ("sole", "under the page the search found first"))


def pct(v):
    return 100.0 * float(np.mean(v)) if len(v) else float("nan")


def chance(a, b):
    """How often a split at least as uneven as a against b comes by chance when both sides are equally likely."""
    n, k = a + b, min(a, b)
    if n == 0:
        return 1.0
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n)


def rows(path):
    with open(path) as fh:
        return {r["uuid"]: r for r in map(json.loads, fh)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True, help="the folder with blind.alone.jsonl and blind.sole.jsonl (90 MB)")
    ap.add_argument("--before", required=True, help="the same files of stage 177 (900 MB)")
    ap.add_argument("--gold", required=True)
    ap.add_argument("--trial", action="store_true")
    args = ap.parse_args()
    with open(args.gold) as fh:
        gold = json.load(fh)
    print("Stage 189: the library at the reading of a page -- 90 MB of enwik9 in the place of 900 MB")
    print()
    print("  the reader is blind of stage 177 as it is: taught with the library of 900 MB, not taught again")
    loss = {}
    for part in ("dev", "test"):
        if args.trial and part == "test":
            continue
        print()
        print("  the %s half, the exact match / F1:" % part)
        for name, what in TEXTS:
            new = rows(os.path.join(args.answers, "blind.%s.jsonl" % name))
            old = rows(os.path.join(args.before, "blind.%s.jsonl" % name))
            keys = sorted(u for u, r in old.items() if r["part"] == part)
            assert keys and all(u in new for u in keys), "%s: the %s half is not answered" % (name, part)
            a = np.array([scores_of(old[u]["answer"], gold[u]) for u in keys])
            b = np.array([scores_of(new[u]["answer"], gold[u]) for u in keys])
            same = sum(old[u]["answer"] == new[u]["answer"] for u in keys)
            only_a, only_b = int((a[:, 0] * (1 - b[:, 0])).sum()), int(((1 - a[:, 0]) * b[:, 0]).sum())
            loss[part, name] = pct(a[:, 0]) - pct(b[:, 0])
            print("    %-5s (%s), %d questions: 900 MB %5.1f / %5.1f, 90 MB %5.1f / %5.1f (%+.1f points of the exact "
                  "match); the same string at %d (%.1f %%); both right %d, only with 900 MB %d, only with 90 MB %d "
                  "(such a split by chance: %.3f)" % (
                      name, what, len(keys), pct(a[:, 0]), pct(a[:, 1]), pct(b[:, 0]), pct(b[:, 1]),
                      pct(b[:, 0]) - pct(a[:, 0]), same, 100.0 * same / len(keys),
                      int((a[:, 0] * b[:, 0]).sum()), only_a, only_b, chance(only_a, only_b)))
    print()
    if args.trial:
        print("  a trial: only the dev half is read; no rule is read")
        return
    worst = max(loss["test", name] for name, _ in TEXTS)
    print("  L: %s (the small library costs %.1f points of the exact match on the test half where it costs the most: "
          "%s; %.1f and less is enough, %.1f and more is not)" % (
              "the small library is enough for the reader" if worst <= ENOUGH else (
                  "the small library is not enough for the reader" if worst >= NOT else
                  "the small library costs a part of the answers"),
              worst, ", ".join("%s %.1f" % (name, loss["test", name]) for name, _ in TEXTS), ENOUGH, NOT))


if __name__ == "__main__":
    main()
