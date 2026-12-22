"""Stage 141: the answers by the rules named in README before the run.

Reads the log-probabilities point141.py saved for the text of the questions of stage 139 (the cell alone and the cell
with the pointer) and the logs of the readings of enwik8.

    python decide141.py
"""
import argparse
import glob
import json
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage139"))
import score139  # noqa: E402

CELL = score139.MAIN
WHOLE = "size-08115"
LN2 = math.log(2)
DATA, LOGS = os.path.join(HERE, "data", "ll"), os.path.join(HERE, "logs")
KINDS = (("closed", "plain"), ("closed", "link"), ("sentence", "plain"), ("sentence", "link"), ("page", "plain"),
         ("page", "link"))


def facts_of(split, library, pointer):
    path = os.path.join(DATA, "%s__%s%s.%s.npy" % (CELL, library, "+pointer" if pointer else "", split))
    if not os.path.exists(path):
        return None, None
    ll = np.load(path)
    return ll, score139.score(ll, score139.probes_of(split))


def written(facts, cond, only=None):
    return score139.share(facts, "written", cond, only)


def no_threshold(ll, probes, cond, form, only=None):
    """Bits of the whole answer, the probability of the middle answer, the shares above 0.1 and above 0.5."""
    sums = np.array([ll[p["at"]:p["at"] + p["length"]].astype(np.float64).sum() for p in probes
                     if p["cond"] == cond and p["form"] == form and (only is None or p["in_passage"] == only)])
    if not len(sums):
        return None
    return (-sums.mean() / LN2, math.exp(np.median(sums)), 100 * (sums > math.log(0.1)).mean(),
            100 * (sums > math.log(0.5)).mean(), len(sums))


def gpt_of(split):
    out = {}
    for path in sorted(glob.glob(os.path.join(HERE, "..", "stage139", "data", "gpt139-*.%s.jsonl" % split))):
        with open(path) as fh:
            out[os.path.basename(path)[len("gpt139-"):-len(".%s.jsonl" % split)]] = [json.loads(line) for line in fh]
    return out


def reading_of(name):
    """(the cell, with the pointer) from the log of a reading of enwik8."""
    path = os.path.join(LOGS, name)
    if not os.path.exists(path):
        return None
    m = re.search(r"POINT141 .* reads \S+ \S+: the cell ([0-9.]+) bits a byte, with the pointer ([0-9.]+)", open(path).read())
    return (float(m.group(1)), float(m.group(2))) if m else None


def main():
    global DATA, LOGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DATA, help="the folder of the saved log-probabilities")
    ap.add_argument("--logs", default=LOGS, help="the folder of the logs of the readings")
    args = ap.parse_args()
    DATA, LOGS = args.data, args.logs
    inside = lambda f: f["in_passage"]
    for split in ("test", "valid"):
        probes = score139.probes_of(split)
        text = score139.region_of(split)
        print("%s: %d facts" % (split, len({p["uuid"] for p in probes})))
        for library in (WHOLE, "size-00900"):
            for pointer in (False, True):
                ll, facts = facts_of(split, library, pointer)
                if ll is None:
                    continue
                score139.in_place(ll, text)
                if not pointer:  # the program check: the cell alone is the reading of stage 139
                    old = os.path.join(HERE, "..", "stage139", "data", "ll", "%s__%s.%s.npy" % (CELL, library, split))
                    if os.path.exists(old):
                        gap = float(np.abs(np.exp(ll.astype(np.float64)) - np.exp(np.load(old).astype(np.float64))).max())
                        assert gap < 2e-3, "the cell alone differs from the reading of stage 139: %.4f" % gap
                        print("  check: the cell alone gives what it gave in stage 139 (largest gap of a probability %.5f)" % gap)
                print("  library %s, %s: written closed %.1f %%, sentence %.1f %%, page %.1f %%, page with the answer in "
                      "it %.1f %% of %d" % ((library, "with the pointer" if pointer else "the cell alone") + tuple(
                          written(facts, c)[0] for c in score139.CONDS) + written(facts, "page", inside)))
                for cond, form in KINDS:
                    r = no_threshold(ll, probes, cond, form)
                    if r:
                        print("      %-8s %-5s: the answer costs %.2f bits, the middle answer gets %.3f, more than 0.1 "
                              "gets %.1f %%, more than 0.5 gets %.1f %% of %d" % ((cond, form) + r))
                r = no_threshold(ll, probes, "page", "plain", True)
                if r:
                    print("      page, the answer in it, plain: %.2f bits, the middle answer %.3f, more than 0.1 %.1f "
                          "%%, more than 0.5 %.1f %% of %d" % r)
        for model, rows in gpt_of(split).items():
            for cond, form in KINDS:
                sums = np.array([r["sum"] for r in rows if r["cond"] == cond and r["form"] == form])
                if len(sums):
                    print("  %-12s %-8s %-5s: the answer costs %.2f bits, the middle answer gets %.3f, more than 0.1 gets "
                          "%.1f %%, more than 0.5 gets %.1f %% of %d" % (
                              model, cond, form, -sums.mean() / LN2, math.exp(np.median(sums)),
                              100 * (sums > math.log(0.1)).mean(), 100 * (sums > math.log(0.5)).mean(), len(sums)))
    print("The rules of README (test, the cell of stage 124 with the library of 8.12 GB and the pointer)")
    _, alone = facts_of("test", WHOLE, False)
    _, facts = facts_of("test", WHOLE, True)
    assert facts is not None and alone is not None, "the reading of the test with the whole library is not there"

    def word_of(v):
        return "reads" if v >= 50 else "partly" if v >= 20 else "does not read"

    a, n = written(facts, "sentence")
    print("  A: with the sentence the answer is written for %.1f %% of %d facts (without the pointer %.1f %%): %s a sentence" % (
        a, n, written(alone, "sentence")[0], word_of(a)))
    b, n = written(facts, "page", inside)
    print("  B: with the page the answer is written for %.1f %% of %d facts whose answer is in it (without the pointer "
          "%.1f %%): %s a page" % (b, n, written(alone, "page", inside)[0], word_of(b)))
    r = reading_of("read141-enwik8-test.log")
    assert r is not None, "the reading of the test of enwik8 is not there"
    assert abs(r[0] - 1.0926) < 0.00051, "the cell alone reads the test of enwik8 at %.4f, not at 1.0926" % r[0]
    gain = 100 * (r[1] / r[0] - 1)
    word = "helps plain reading too" if gain <= -0.5 else "hinders" if gain >= 0.1 else "neither helps nor hinders"
    print("  C: the test of enwik8: %.4f without the pointer, %.4f with it (%+.2f %%): the pointer %s" % (r[0], r[1], gain, word))
    v = reading_of("read141-enwik8-valid.log")
    if v:
        print("  D: the valid of enwik8: %.4f without the pointer, %.4f with it (%+.2f %%)" % (v[0], v[1], 100 * (v[1] / v[0] - 1)))
    print("  D: closed book with the pointer: %.1f %% (without %.1f %%)" % (written(facts, "closed")[0], written(alone, "closed")[0]))
    _, valid = facts_of("valid", WHOLE, True)
    if valid:
        print("  D: valid: sentence %.1f %% of %d, page with the answer in it %.1f %% of %d" % (
            written(valid, "sentence") + written(valid, "page", inside)))


if __name__ == "__main__":
    main()
