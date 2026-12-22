"""Stage 139, for reading: what the whole answer gets, without a threshold, cells next to GPT-2.

"Written" of score139.py asks for more than a half at every byte.  GPT-2 hardly ever gives a half to one answer, so
next to it the cells are read by three numbers that do not depend on how the answer is cut (bytes or tokens):

  bits     what the whole answer costs on average (minus the binary logarithm of its probability);
  middle   the probability of the answer that stands in the middle when the answers are put in order;
  > 0.1    the share of the answers that get more than a tenth (and > 0.5: more than a half).

They are counted for every kind of page and every form apart, from the saved log-probabilities of the bytes
(data/ll/*.npy, written by read139.py) and from the sums of GPT-2 (data/gpt139-*.jsonl, written by gpt139.py).  One
difference stays: where a space stands before the answer GPT-2 has to give the space too (it is a part of its token),
the cells get it as read.  No rules.

    python3 bits139.py            (after run139.sh; the lines of GPT-2 are there when gpt139.py has run)
"""
import glob
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score139 import HERE, probes_of, readings  # noqa: E402

KINDS = (("closed", "plain"), ("closed", "link"), ("sentence", "plain"), ("page", "plain"), ("page", "link"))
LN2 = math.log(2)


def line(sums):
    s = np.sort(np.asarray(sums, dtype=np.float64))
    return "%6.2f bits, the middle answer %.3f, more than 0.1: %5.1f %%, more than 0.5: %5.1f %%" % (
        -s.mean() / LN2, math.exp(s[len(s) // 2]), 100.0 * (s > math.log(0.1)).mean(), 100.0 * (s > math.log(0.5)).mean())


def table(split):
    probes = probes_of(split)
    key = lambda p: (p["uuid"], p["cond"], p["form"])
    readers = []  # (label, {key: the natural logarithm of the probability of the whole answer})
    for cell, library, path in readings(split):
        ll = np.load(path)
        readers.append(("%s %s" % (cell, library),
                        {key(p): float(ll[p["at"]:p["at"] + p["length"]].astype(np.float64).sum()) for p in probes}))
    cells = len(readers)
    for path in sorted(glob.glob(os.path.join(HERE, "data", "gpt139-*.%s.jsonl" % split))):
        with open(path) as fh:
            got = {key(g): g["sum"] for g in map(json.loads, fh)}
        readers.append((os.path.basename(path)[len("gpt139-"):-len(".%s.jsonl" % split)], got))
    print("%s: %d answers" % (split, len(probes)))
    for cond, form in KINDS:
        mine = [key(p) for p in probes if (p["cond"], p["form"]) == (cond, form)]
        print("  %s, %s (%d answers)" % (cond, form, len(mine)))
        for label, got in readers:
            have = [got[k] for k in mine if k in got]
            if have:
                print("    %-64s %s%s" % (label, line(have), "" if len(have) == len(mine) else "   (%d answers)" % len(have)))
    # answer by answer: the last cell reading of the list (the main cell with its largest library comes before the
    # 11-epoch cells, so it is picked by name) against every GPT-2
    best, best_got = None, None
    for label, got in readers[:cells]:
        if "rotate124" in label:
            best, best_got = label, got
    if best is not None:
        for label, got in readers[cells:]:
            print("  answer by answer, %s against %s:" % (best, label))
            for cond, form in KINDS:
                pairs = [(best_got[key(p)], got[key(p)]) for p in probes
                         if (p["cond"], p["form"]) == (cond, form) and key(p) in got]
                if pairs:
                    print("    %-9s %-5s the cell gives the answer more than %s at %5.1f %% of %d answers" % (
                        cond, form, label, 100.0 * sum(a > b for a, b in pairs) / len(pairs), len(pairs)))


def main():
    for split in ("test", "valid"):
        table(split)
        print()


if __name__ == "__main__":
    main()
