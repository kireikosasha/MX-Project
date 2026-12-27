"""Stage 186: how wide the cell must be for the device to answer -- the rules of README.

    python decide186.py --answers data/answers --base ../stage177/data/answers --gold ../stage175/data/gold.json \
        --logs logs --teach logs --cells ../stage129/logs

--answers is the folder with c128.alone.jsonl, c128.sole.jsonl, c64.alone.jsonl, c64.sole.jsonl (a reader of the
shape of blind over the cells dm-128 and dm-64), --base the folder with blind.alone.jsonl and blind.sole.jsonl (blind
over dm-256, stage 177), --logs the folder with the logs of the states (the bits of a cell on a text), --teach the
folder with the logs of the teaching, --cells the logs of stage 129 (the weights of the cells and their bits on the
standard test of enwik8).  The answers are scored as SQuAD scores them (span175.scores_of).  --trial: only the dev
half, no rule is read.
"""
import argparse
import json
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage175"))
from span175 import scores_of  # noqa: E402

RAISES, NOT, BEND = 3.0, 1.0, 3.0  # points of the exact match: a doubling of the width; the bend of the line
WIDTHS = (64, 128, 256)
# the cell of the device and blind over it: the weights (stage 123 and stage 177), the standard test of enwik8
# (stage 124: logs of rotate124), the bits on the two texts (stage 181: logs/states-alone.log, states-sole.log)
BASE = dict(cell=1364441, reader=340722, test=1.0926, bits=dict(alone=0.8213, sole=0.8132), epoch="5 of 5")
TEXTS = (("alone", "the question alone under its page"), ("sole", "the question alone under the page a search found"))


def pct(v):
    return 100.0 * float(np.mean(v)) if len(v) else float("nan")


def chance(a, b):
    """How often a split at least as uneven as a against b comes by chance when both sides are equally likely."""
    n, k = a + b, min(a, b)
    if n == 0:
        return 1.0
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n)


def answers(path, part):
    out = {}
    with open(path) as fh:
        for r in map(json.loads, fh):
            if r["part"] != part:
                continue
            assert r["uuid"] not in out, r["uuid"]
            out[str(r["uuid"])] = str(r["answer"])
    return out


def marks(said, gold, keys):
    """(the exact match, F1) of every answer, in the order of the keys."""
    m = np.array([scores_of(said[k], gold[k]) for k in keys], dtype=np.float64).reshape(-1, 2)
    return m[:, 0], m[:, 1]


def pair(a, b, left, right):
    both, only_a, only_b = int((a * b).sum()), int((a * (1 - b)).sum()), int(((1 - a) * b).sum())
    return "%s against %s: both right %d, only %s %d, only %s %d, neither %d (such a split by chance: %.3f)" % (
        left, right, both, left, only_a, right, only_b, len(a) - both - only_a - only_b, chance(only_a, only_b))


def found(pattern, path, default=None):
    if not os.path.exists(path):
        return default
    with open(path, errors="replace") as fh:
        got = re.findall(pattern, fh.read())
    return got[-1] if got else default


def cell_of(args, w):
    """The weights of a cell, its bits on the standard test, the weights of the reader over it, the epoch kept, the
    bits of the cell on the two texts."""
    if w == 256:
        return BASE
    log = os.path.join(args.cells, "enwik8__rotate124-foreign-s%d-depth2-dm-%d-e33.log" % (w, w))
    weights = found(r"model dm\s+weights (\d+)", log)
    test = found(r"RESULT .* weights \d+ valid [0-9.]+ test ([0-9.]+)", log)
    teach = os.path.join(args.teach, "teach-c%d.log" % w)
    bits = {t: found(r"bytes read by the cell at ([0-9.]+) bits", os.path.join(args.logs, "states-c%d-%s.log" % (w, t)))
            for t, _ in TEXTS}
    return dict(cell=int(weights) if weights else 0, test=float(test) if test else float("nan"),
                reader=int(found(r"a third reader of (\d+) weights", teach, 0)),
                epoch=found(r"teach done: kept epoch (\d+ of \d+)", teach, "?"),
                bits={t: float(b) if b else float("nan") for t, b in bits.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--logs", required=True)
    ap.add_argument("--teach", required=True)
    ap.add_argument("--cells", required=True)
    ap.add_argument("--trial", action="store_true")
    args = ap.parse_args()
    with open(args.gold) as fh:
        gold = json.load(fh)
    cells = {w: cell_of(args, w) for w in WIDTHS}

    def path(w, text):
        if w == 256:
            return os.path.join(args.base, "blind.%s.jsonl" % text)
        return os.path.join(args.answers, "c%d.%s.jsonl" % (w, text))

    print("Stage 186: how wide the cell must be for the device to answer (the device without the pointers: a cell "
          "and a reader of the shape of blind over its states)")
    print()
    print("  the cells, taught by one recipe (33 epochs, the memory of the library), and the readers over them:")
    for w in WIDTHS:
        c = cells[w]
        print("    dm-%-3d: the cell %7d weights (the standard test of enwik8 at %.4f bits), the reader %d weights "
              "(kept epoch %s), the device %d weights; the cell reads the questions alone at %.4f bits, under the "
              "found page at %.4f" % (w, c["cell"], c["test"], c["reader"], c["epoch"], c["cell"] + c["reader"],
                                      c["bits"]["alone"], c["bits"]["sole"]))
    em = {}
    for part, title in (("dev", "the dev half (the epoch of a reader is chosen on the questions alone here)"),
                        ("test", "the test half")):
        if args.trial and part == "test":
            continue
        print()
        print("  %s:" % title)
        for text, what in TEXTS:
            said = {w: answers(path(w, text), part) for w in WIDTHS}
            keys = sorted(set(said[64]) & set(said[128]) & set(said[256]))
            assert keys and all(len(said[w]) == len(keys) for w in (64, 128)), "the answers of %s, %s" % (text, part)
            assert all(k in gold for k in keys)
            got = {w: marks(said[w], gold, keys) for w in WIDTHS}
            print("    %s, %d questions:" % (what, len(keys)))
            for w in WIDTHS:
                em[part, text, w] = pct(got[w][0])
                print("      dm-%-3d: the exact match %5.1f %%, F1 %5.1f %%" % (w, pct(got[w][0]), pct(got[w][1])))
            print("      " + pair(got[128][0], got[64][0], "dm-128", "dm-64"))
            print("      " + pair(got[256][0], got[128][0], "dm-256", "dm-128"))
            print("      " + pair(got[256][0], got[64][0], "dm-256", "dm-64"))
    print()
    if args.trial:
        print("  a trial: the test half is not read, no rule is decided")
        return
    e = {w: em["test", "alone", w] for w in WIDTHS}
    step = (e[256] - e[64]) / 2.0
    low, high = e[128] - e[64], e[256] - e[128]
    said = "the width of the cell raises the answer" if step >= RAISES else (
        "the width of the cell does not raise the answer" if step <= NOT else "the width of the cell raises the "
                                                                              "answer a little")
    print("  S: %s (%+.1f points of the exact match a doubling, from dm-64 to dm-256 on the questions alone, the test "
          "half; the thresholds are %.1f and %.1f)" % (said, step, RAISES, NOT))
    bend = high - low
    said = "the gain of a doubling grows with the width" if bend >= BEND else (
        "the gain of a doubling falls with the width" if bend <= -BEND else "the gain of a doubling holds")
    print("  B: %s (dm-64 to dm-128 %+.1f, dm-128 to dm-256 %+.1f, the difference %+.1f; the threshold is %.1f)" % (
        said, low, high, bend, BEND))
    print()
    print("  for reading:")
    s = {w: em["test", "sole", w] for w in WIDTHS}
    print("    under the page a search found: dm-64 to dm-128 %+.1f, dm-128 to dm-256 %+.1f (%+.1f a doubling)" % (
        s[128] - s[64], s[256] - s[128], (s[256] - s[64]) / 2.0))
    print("    the line through the two widest cells gives dm-512 %.1f %% of the questions alone and %.1f %% under "
          "the found page (a guess: no such cell is taught)" % (e[256] + high, s[256] + (s[256] - s[128])))
    for w in (64, 128):
        c = cells[w]
        print("    dm-%-3d: the device is %.1f times smaller than the device on dm-256 and gives %.1f %% of its "
              "answers" % (w, (BASE["cell"] + BASE["reader"]) / max(c["cell"] + c["reader"], 1),
                           100.0 * e[w] / e[256]))


if __name__ == "__main__":
    main()
