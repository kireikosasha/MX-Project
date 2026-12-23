"""Stage 141, a reading after the run: is the answer among the words the pointer may choose?  For the plain answers
of the question text of stage 139: whether one of the candidates (the last CANDS words of the same page) is the first
word of the answer, how far back the nearest one stands and how many candidates there are.  The cell is not needed.

    python reach141.py [--split test]
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import point141  # noqa: E402
import cache114 as cache  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", default=os.path.join(HERE, "..", "stage139", "data", "facts8"))
    ap.add_argument("--probes", default=os.path.join(HERE, "..", "stage139", "data", "probes.jsonl"))
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    data = open(args.text, "rb").read()
    _, valid, test = cache.layout(data, "standard")
    lo, hi = valid if args.split == "valid" else test
    text = cache.Text(data[lo:hi])
    with open(args.probes) as fh:
        probes = [p for p in map(json.loads, fh) if p["split"] == args.split and p["form"] == "plain"]
    points = point141.Points(np.asarray(text.x), np.asarray(text.doc))
    where = {int(a): i for i, a in enumerate(points.at)}
    out = {}
    for p in probes:
        if p["cond"] == "closed":
            continue
        i = where[p["at"]]
        _, _, _, there, lead, clen = points.candidates(np.array([i]))
        ok = there[0] & (lead[0] >= clen[0]) & (clen[0] == points.run[i])
        kind = p["cond"] if p["cond"] == "sentence" else (
            "page, the answer in it" if p["in_passage"] else "page, the answer not in it")
        r = out.setdefault(kind, [0, 0, [], []])
        r[0] += 1
        r[1] += bool(ok.any())
        r[3].append(int(there[0].sum()))
        if ok.any():
            r[2].append(int(np.flatnonzero(ok)[0]) + 1)
    print("%s, the last %d words of the page as candidates" % (args.split, point141.CANDS))
    for kind in sorted(out):
        n, got, back, seen = out[kind]
        print("  %-26s the first word of the answer is a candidate for %5.1f %% of %4d facts; the nearest stands %s "
              "words back (the middle fact); %d candidates (the middle fact)" % (
                  kind + ":", 100 * got / n, n, "%d" % np.median(back) if back else "-", np.median(seen)))


if __name__ == "__main__":
    main()
