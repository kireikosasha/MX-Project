"""Stage 194, a look after the run (no rule): where the new search moves the page of a question and what the reader
of stage 182 does there.

    python look194.py --answers data/answers/pair.jsonl --base ../stage182/data/answers/pair.jsonl \
        --gold ../stage175/data/gold.json

A question is put by the place of its own page among the pages found: the first, the second or third, further or
not found -- by the search over the words alone and by the new search.  For every group: how many questions, and
the exact match of the reader with one page and with three pages of either search.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage175"))
from span175 import scores_of  # noqa: E402

PLACES = ("the first", "the 2nd or 3rd", "further or not found")


def place(home):
    return 0 if home == 0 else 1 if 0 < home < 3 else 2


def rows_of(path, part):
    with open(path) as fh:
        return {str(r["uuid"]): r for r in map(json.loads, fh) if r["part"] == part}


def pct(v):
    return 100.0 * float(np.mean(v)) if len(v) else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--gold", required=True)
    args = ap.parse_args()
    with open(args.gold) as fh:
        gold = json.load(fh)
    for part in ("dev", "test"):
        new, old = rows_of(args.answers, part), rows_of(args.base, part)
        keys = sorted(old)
        assert sorted(new) == keys and keys
        was = np.array([place(old[k]["home"]) for k in keys])
        now = np.array([place(new[k]["home"]) for k in keys])
        em = {}
        for name, rows in (("old", old), ("new", new)):
            for many in ("1", "3"):
                em[name, many] = np.array([scores_of(rows[k][many]["answer"], gold[k])[0] for k in keys])
        print("the %s half, %d questions; the page of the question by the words alone -> by the new search: the "
              "questions; the exact match with one page (the words / the new search) and with three pages" % (
                  part, len(keys)))
        for a in range(3):
            for b in range(3):
                m = (was == a) & (now == b)
                if not m.any():
                    continue
                print("  %-21s -> %-21s %5d   one page %5.1f / %5.1f   three pages %5.1f / %5.1f (%+d answers)" % (
                    PLACES[a], PLACES[b], int(m.sum()), pct(em["old", "1"][m]), pct(em["new", "1"][m]),
                    pct(em["old", "3"][m]), pct(em["new", "3"][m]),
                    int(em["new", "3"][m].sum() - em["old", "3"][m].sum())))
        same = np.array([new[k]["3"]["answer"] == old[k]["3"]["answer"] for k in keys])
        print("  with three pages the reader gives the same answer by either search for %d questions (%.1f %%)" % (
            int(same.sum()), pct(same)))
        late = np.array([new[k]["home"] in (1, 2) for k in keys])
        took = np.array([new[k]["3"]["page"] == new[k]["home"] for k in keys])
        print("  the new search, the page of the question the 2nd or 3rd (%d questions): the reader of three pages "
              "takes the answer from it at %.1f %%, right at %.1f %% of those; right at %.1f %% of the group" % (
                  int(late.sum()), pct(took[late]), pct(em["new", "3"][late & took]), pct(em["new", "3"][late])))
        first = np.array([new[k]["home"] == 0 for k in keys])
        print("  the new search, the page of the question the first (%d questions): one page %.1f %%, three pages "
              "%.1f %%" % (int(first.sum()), pct(em["new", "1"][first]), pct(em["new", "3"][first])))
    print("LOOK194 done")


if __name__ == "__main__":
    main()
