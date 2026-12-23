"""Stage 144: the choice among the pointers by the dev part of the school, and the answers by the rules of README.

    python decide144.py --choose      # the table of the teachings; the last line is the name of the chosen pointer
    python decide144.py [--split test]
"""
import argparse
import glob
import json
import math
import os
import re
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage139"))
import score139  # noqa: E402
import point144  # noqa: E402
import states144  # noqa: E402

CELL = score139.MAIN
LN2 = math.log(2)
HALF = math.log(0.5)
NAMES = ("base", "wide", "prev4", "prev4-wide")
DONE = re.compile(r"POINT144 teach done: kept epoch (\d+) of (\d+) \(written ([0-9.]+) % of the dev answers, an answer "
                  r"costs ([0-9.]+) bits, all bytes ([0-9.]+)\)")


def teachings(logs):
    out = {}
    for name in NAMES:
        path = os.path.join(logs, "teach144-%s.log" % name)
        if os.path.exists(path):
            text = open(path).read()
            m, w = DONE.search(text), re.search(r"a pointer of (\d+) weights", text)
            if m:
                out[name] = dict(epoch=int(m.group(1)), epochs=int(m.group(2)), written=float(m.group(3)),
                                 bits=float(m.group(4)), all=float(m.group(5)), weights=int(w.group(1)))
    return out


def choose(logs):
    got = teachings(logs)
    assert got, "no teaching has ended"
    for name in NAMES:
        if name in got:
            g = got[name]
            print("%-11s %7d weights: kept epoch %d of %d, the dev part: written %.1f %% of the answers, an answer costs "
                  "%.2f bits, all bytes %.4f bits" % (name, g["weights"], g["epoch"], g["epochs"], g["written"], g["bits"], g["all"]))
    best = max(got, key=lambda n: (got[n]["written"], -got[n]["bits"]))
    print("the chosen pointer (the most dev answers written; then the cheapest dev answer):")
    print(best)
    return best


def new_relations(relations):
    return {r for i, r in enumerate(sorted(relations)) if i % 3 == 0}


def sums_of(ll, probes):
    return {(p["uuid"], p["cond"]): ll[p["at"]:p["at"] + p["length"]].astype(np.float64) for p in probes}


def look(head, points, probes):
    """At the place where each answer begins: the weight of "none of them", the weight of the candidates that are
    the first word of the answer, whether the candidate with the most weight is that word."""
    where = {int(a): i for i, a in enumerate(points.at)}
    out = {}
    order = sorted(range(len(probes)), key=lambda i: probes[i]["at"])
    with torch.no_grad():
        for s in range(0, len(order), 64):
            part = order[s:s + 64]
            pts = np.array([where[probes[i]["at"]] for i in part])
            logw, _, there, lead, clen = point144.weights_of(head, points, pts)
            w = np.exp(np.asarray(logw, dtype=np.float64))
            right = there & (lead >= clen) & (clen == points.run[pts][:, None])
            top = w[:, 1:].argmax(1)
            for b, i in enumerate(part):
                p = probes[i]
                out[(p["uuid"], p["cond"])] = (w[b, 0], (w[b, 1:] * right[b]).sum(), bool(right[b, top[b]]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--choose", action="store_true")
    ap.add_argument("--split", default="test")
    ap.add_argument("--data", default=os.path.join(HERE, "data"))
    ap.add_argument("--logs", default=os.path.join(HERE, "logs"))
    ap.add_argument("--rules", action="store_true", help="print the lines of the rules for another split too (a trial)")
    args = ap.parse_args()
    if args.choose:
        choose(args.logs)
        return
    chosen = choose(args.logs)
    probes = [p for p in score139.probes_of(args.split) if p["form"] == "plain" and p["cond"] in ("sentence", "page")]
    new = new_relations({p["relation"] for p in probes})
    groups = (("sentence", "known", lambda p: p["cond"] == "sentence" and p["relation"] not in new),
              ("sentence", "new", lambda p: p["cond"] == "sentence" and p["relation"] in new),
              ("page+", "known", lambda p: p["cond"] == "page" and p["in_passage"] and p["relation"] not in new),
              ("page+", "new", lambda p: p["cond"] == "page" and p["in_passage"] and p["relation"] in new),
              ("sentence", "all", lambda p: p["cond"] == "sentence"),
              ("page+", "all", lambda p: p["cond"] == "page" and p["in_passage"]))
    keys = {(c, g): [(p["uuid"], p["cond"]) for p in probes if pick(p)] for c, g, pick in groups}
    readers = []
    old = "%s__size-08115%%s.%s.npy" % (CELL, args.split)
    for label, path in (("the cell alone", os.path.join(HERE, "..", "stage141", "data", "ll", old % "")),
                        ("the pointer of stage 141", os.path.join(HERE, "..", "stage141", "data", "ll", old % "+pointer")),
                        ("the pointer of stage 142", os.path.join(HERE, "..", "stage142", "data", "ll", old % "+pointer"))):
        if os.path.exists(path):
            readers.append((label, sums_of(np.load(path), probes), None))
    points = states144.load(os.path.join(args.data, "states", "facts-%s" % args.split))
    for name in NAMES:
        path = os.path.join(args.data, "ll", "%s.facts-%s.npy" % (name, args.split))
        if os.path.exists(path):
            head, _ = point144.head_of(os.path.join(args.data, "heads", name + ".pt"))
            readers.append(("stage 144 " + name + (" (chosen)" if name == chosen else ""),
                            sums_of(np.load(path), probes), look(head, points, probes)))
    gpt = []
    for path in sorted(glob.glob(os.path.join(HERE, "..", "stage139", "data", "gpt139-*.%s.jsonl" % args.split))):
        with open(path) as fh:
            got = {(r["uuid"], r["cond"]): r["sum"] for r in map(json.loads, fh) if r["form"] == "plain"}
        gpt.append((os.path.basename(path)[len("gpt139-"):-len(".%s.jsonl" % args.split)], got))
    table = {}
    print("%s: the plain answers of stage 139" % args.split)
    for cond, group, _ in groups:
        ks = keys[(cond, group)]
        print("  %s, %s relations (%d facts)" % ("with the sentence" if cond == "sentence" else
                                               "with the page that holds the answer", group, len(ks)))
        for label, sums, seen in readers:
            written = 100 * np.mean([bool((sums[k] > HALF).all()) for k in ks])
            whole = np.array([sums[k].sum() for k in ks])
            line = "    %-32s written %5.1f %%; the answer costs %5.2f bits, the middle answer gets %.3f, more than 0.1 " \
                   "gets %5.1f %%" % (label, written, -whole.mean() / LN2, math.exp(np.median(whole)),
                                      100 * (whole > math.log(0.1)).mean())
            if seen is not None:
                v = np.array([seen[k] for k in ks], dtype=np.float64)
                line += "; 'none of them' gets %.2f, the words of the answer %.2f, the first choice is the answer at " \
                        "%5.1f %%" % (v[:, 0].mean(), v[:, 1].mean(), 100 * v[:, 2].mean())
            print(line)
            table[(label.replace(" (chosen)", ""), cond, group)] = (written, -whole.mean() / LN2)
        for label, got in gpt:
            whole = np.array([got[k] for k in ks])
            print("    %-32s the whole answer more than a half %5.1f %%; the answer costs %5.2f bits, the middle answer "
                  "gets %.3f, more than 0.1 gets %5.1f %%" % (label, 100 * (whole > HALF).mean(), -whole.mean() / LN2,
                                                             math.exp(np.median(whole)), 100 * (whole > math.log(0.1)).mean()))
    plain = {}
    for name in NAMES:
        path = os.path.join(args.data, "ll", "%s.enwik8-test.npy" % name)
        if os.path.exists(path):
            plain[name] = -np.load(path).astype(np.float64).mean() / LN2
    if args.split != "test" and not args.rules:
        return
    mine = "stage 144 " + chosen
    word = lambda v: "reads" if v >= 50 else "in part" if v >= 20 else "does not read"
    print("The rules of README (%s, the pointer chosen by the dev part of the school: %s)" % (args.split, chosen))
    a, b = table[(mine, "sentence", "known")], table[(mine, "sentence", "new")]
    print("  A: known relations, with the sentence: written %.1f %% of %d: %s" % (a[0], len(keys[("sentence", "known")]), word(a[0])))
    print("  B: new relations, with the sentence: written %.1f %% of %d: %s" % (b[0], len(keys[("sentence", "new")]), word(b[0])))
    base = table.get(("the pointer of stage 142", "sentence", "all"))
    now = table[(mine, "sentence", "all")]
    if base:
        d = base[1] - now[1]
        print("  C: the answer with the sentence costs %.2f bits (the pointer of stage 142: %.2f; %.2f bits less): %s" % (
            now[1], base[1], d, "seeing more helps to choose" if d >= 0.5 else "helps a little" if d >= 0.2 else
            "does not help"))
    if chosen in plain:
        cell = -states144.load(os.path.join(args.data, "states", "enwik8-test")).ll.mean() / LN2
        before = 1.0810
        change = 100 * (plain[chosen] / before - 1)
        print("  D: the test of enwik8: %.4f with the chosen pointer, %.4f with the pointer of stage 141 (%+.2f %%), %.4f "
              "without a pointer: %s" % (plain[chosen], before, change, cell,
                                         "costs plain reading" if change >= 0.1 else
                                         "helps plain reading too" if change <= -0.1 else "does not cost plain reading"))
        for name in NAMES:
            if name in plain and name != chosen:
                print("  E: the test of enwik8 with %s: %.4f" % (name, plain[name]))
    c, e = table[(mine, "page+", "known")], table[(mine, "page+", "new")]
    print("  E: with the page that holds the answer: known relations written %.1f %% (%.2f bits), new relations %.1f %% "
          "(%.2f bits)" % (c[0], c[1], e[0], e[1]))


if __name__ == "__main__":
    main()
