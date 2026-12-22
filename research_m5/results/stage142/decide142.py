"""Stage 142: the answers by the rules named in README before the run.

Reads the log-probabilities point141.py saved for the text of the questions of stage 139 with the pointer of the
school (data/ll of this stage) and with the pointer of stage 141 (its data/ll), and the logs of the readings of enwik8.

    python decide142.py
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


def new_relations(relations):
    """Of the relations in sorted order, those whose place is divisible by three: the school does not ask them."""
    return {r for i, r in enumerate(sorted(relations)) if i % 3 == 0}


def reading(folder, split, pointer=True):
    path = os.path.join(folder, "%s__%s%s.%s.npy" % (CELL, WHOLE, "+pointer" if pointer else "", split))
    return np.load(path) if os.path.exists(path) else None


def enwik8_of(folder, name):
    path = os.path.join(folder, name)
    if not os.path.exists(path):
        return None
    m = re.search(r"POINT141 .* reads \S+ \S+: the cell ([0-9.]+) bits a byte, with the pointer ([0-9.]+)", open(path).read())
    return (float(m.group(1)), float(m.group(2))) if m else None


def no_threshold(sums):
    """From the log-probabilities of whole answers: bits, the probability of the middle answer, the shares above 0.1
    and above 0.5."""
    sums = np.asarray(sums, dtype=np.float64)
    return (-sums.mean() / LN2, math.exp(np.median(sums)), 100 * (sums > math.log(0.1)).mean(),
            100 * (sums > math.log(0.5)).mean(), len(sums))


def whole_answers(split, rows, new):
    """For reading: the whole plain answer without a threshold, for the cell with each pointer and for GPT-2 (the
    files of stage 139), known and new relations apart."""
    probes = [p for p in score139.probes_of(split) if p["form"] == "plain"]
    kinds = (("sentence", None, "with the sentence"), ("page", True, "with the page that holds the answer"))
    of = {(p["uuid"], p["cond"]): p for p in probes}
    readers = [(label, {(p["uuid"], p["cond"]): float(ll[p["at"]:p["at"] + p["length"]].astype(np.float64).sum())
                        for p in probes}) for label, ll in rows if ll is not None]
    for path in sorted(glob.glob(os.path.join(HERE, "..", "stage139", "data", "gpt139-*.%s.jsonl" % split))):
        with open(path) as fh:
            got = {(r["uuid"], r["cond"]): r["sum"] for r in map(json.loads, fh) if r["form"] == "plain"}
        readers.append((os.path.basename(path)[len("gpt139-"):-len(".%s.jsonl" % split)], got))
    for cond, need, name in kinds:
        for group, pick in (("known relations", lambda p: p["relation"] not in new), ("new relations", lambda p: p["relation"] in new)):
            keys = [k for k, p in of.items() if k[1] == cond and pick(p) and (need is None or p["in_passage"])]
            print("  the whole plain answer %s, %s (%d facts):" % (name, group, len(keys)))
            for label, got in readers:
                print("      %-26s costs %5.2f bits, the middle answer gets %.3f, more than 0.1 gets %5.1f %%, more "
                      "than 0.5 gets %5.1f %%" % ((label,) + no_threshold([got[k] for k in keys])[:4]))


def word_of(v):
    return ">= 50" if v >= 50 else ">= 20" if v >= 20 else "< 20"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "data", "ll"), help="the readings with the pointer of the school")
    ap.add_argument("--logs", default=os.path.join(HERE, "logs"))
    ap.add_argument("--before", default=os.path.join(HERE, "..", "stage141", "data", "ll"),
                    help="the readings with the pointer of stage 141")
    ap.add_argument("--before-logs", default=os.path.join(HERE, "..", "stage141", "logs"))
    args = ap.parse_args()
    share = score139.share
    out = {}
    for split in ("test", "valid"):
        probes = score139.probes_of(split)
        text = score139.region_of(split)
        new = new_relations({p["relation"] for p in probes})
        assert len(new) == 12 and len({p["relation"] for p in probes}) == 35
        known = lambda f: f["relation"] not in new
        fresh = lambda f: f["relation"] in new
        print("%s: %d facts; the relations the school does not ask: %s" % (
            split, len({p["uuid"] for p in probes}), " ".join(sorted(new))))
        rows = (("the cell alone", reading(args.before, split, False)),
                ("the pointer of stage 141", reading(args.before, split)),
                ("the pointer of the school", reading(args.data, split)))
        for label, ll in rows:
            if ll is None:
                continue
            score139.in_place(ll, text)
            facts = score139.score(ll, probes)
            out[split, label] = facts
            for name, pick in (("known relations", known), ("new relations", fresh)):
                inside = lambda f: pick(f) and f["in_passage"]
                bits = {c: np.mean([f["bits"][c] for f in facts if pick(f)]) for c in score139.CONDS}
                print("  %-26s %-15s written: closed %5.1f %%, sentence %5.1f %% of %d, page %5.1f %%, page with the "
                      "answer in it %5.1f %% of %d; bits of the plain answer %.2f / %.2f / %.2f" % (
                          label, name, share(facts, "written", "closed", pick)[0], *share(facts, "written", "sentence", pick),
                          share(facts, "written", "page", pick)[0], *share(facts, "written", "page", inside),
                          bits["closed"], bits["sentence"], bits["page"]))
        whole_answers(split, rows, new)
        facts = out.get((split, "the pointer of the school"))
        if facts and split == "test":
            print("  by relation, the pointer of the school (sentence / page with the answer in it; * new):")
            for rel in sorted({f["relation"] for f in facts}):
                one = lambda f: f["relation"] == rel
                print("    %s%-6s %5.1f %% / %5.1f %% of %d" % (
                    "*" if rel in new else " ", rel, share(facts, "written", "sentence", one)[0],
                    *share(facts, "written", "page", lambda f: one(f) and f["in_passage"])))
    print("The rules of README (test of stage 139, the cell of stage 124 with the library of 8.12 GB)")
    facts = out.get(("test", "the pointer of the school"))
    assert facts is not None, "the reading of the test with the pointer of the school is not there"
    probes = score139.probes_of("test")
    new = new_relations({p["relation"] for p in probes})
    known = lambda f: f["relation"] not in new
    fresh = lambda f: f["relation"] in new
    before = out.get(("test", "the pointer of stage 141"))
    was = lambda pick: (" (the pointer of stage 141: %.1f %%)" % share(before, "written", "sentence", pick)[0]) if before else ""
    a, n = share(facts, "written", "sentence", known)
    print("  A: known relations, new facts, with the sentence: written %.1f %% of %d%s: %s -- %s" % (
        a, n, was(known), word_of(a),
        "the school teaches to read" if a >= 50 else "partly" if a >= 20 else "the school does not teach to read"))
    b, n = share(facts, "written", "sentence", fresh)
    print("  B: new relations, with the sentence: written %.1f %% of %d%s: %s -- %s" % (
        b, n, was(fresh), word_of(b),
        "reading carries over to questions the school did not ask" if b >= 50 else "partly" if b >= 20 else "does not carry over"))
    for name, pick in (("known", known), ("new", fresh)):
        c, n = share(facts, "written", "page", lambda f: pick(f) and f["in_passage"])
        print("  C: %s relations, with the page that holds the answer: written %.1f %% of %d" % (name, c, n))
    now, old = enwik8_of(args.logs, "read142-enwik8-test.log"), enwik8_of(args.before_logs, "read141-enwik8-test.log")
    assert now is not None and old is not None, "the readings of the test of enwik8 are not there"
    assert abs(now[0] - 1.0926) < 0.00051 and abs(old[0] - 1.0926) < 0.00051, "the cell alone does not read the test at 1.0926"
    gap = 100 * (now[1] / old[1] - 1)
    print("  D: the test of enwik8: %.4f with the pointer of the school, %.4f with the pointer of stage 141 (%+.2f %%), "
          "%.4f without a pointer: the school %s plain reading" % (
              now[1], old[1], gap, now[0], "costs" if gap >= 0.1 else "does not cost"))
    print("  E: closed book: known relations %.1f %%, new relations %.1f %%" % (
        share(facts, "written", "closed", known)[0], share(facts, "written", "closed", fresh)[0]))
    valid = out.get(("valid", "the pointer of the school"))
    if valid:
        print("  E: valid of stage 139, with the sentence: known %.1f %% of %d, new %.1f %% of %d" % (
            share(valid, "written", "sentence", known) + share(valid, "written", "sentence", fresh)))


if __name__ == "__main__":
    main()
