"""Stage 139: the answers scored one by one, and the rules named in README before the run.

An answer is "written" when each of its bytes gets more than half of the probability from the cell: then a reader
that always takes the likeliest byte writes this answer and no other.  (A lower bound of that greedy reader: it may
also be right with less than a half.)  A fact counts for a kind of page if its answer is written in the plain or in the
link form.  The cells: the 33-epoch cell of stage 124 with the library (main) and its control without one; the
11-epoch cells of stages 123 and 116 for reading.

    python score139.py            (reads data/probes.jsonl and data/ll/*.npy, prints the table and the rules)
    python score139.py --show 12  (also the first facts of the test one by one, with the probability of each byte)
"""
import argparse
import collections
import glob
import json
import math
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MAIN = "enwik8__rotate124-foreign-s256-depth2-dm-256-e33"
BARE = "enwik8__control124-bytes-s256-dm-256-e33"
DEV = "enwik8__dev-dm-256-e11-foreign"
DEV0 = "enwik8__dev-dm-256-e11-bytes"
HALF = math.log(0.5)
CONDS = ("closed", "sentence", "page")
MB = 10 ** 6
REGION = dict(valid=(90 * MB, 91 * MB), test=(95 * MB, 100 * MB))


def probes_of(split):
    with open(os.path.join(HERE, "data", "probes.jsonl")) as fh:
        return [p for p in map(json.loads, fh) if p["split"] == split]


def region_of(split):
    """The bytes of a split of the text, and a check that every answer stands where its record says."""
    lo, hi = REGION[split]
    with open(os.path.join(HERE, "data", "facts8"), "rb") as fh:
        fh.seek(lo)
        text = fh.read(hi - lo)
    for p in probes_of(split):
        answer = p["obj"].replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")
        assert text[p["at"]:p["at"] + p["length"]] == answer.encode(), "the text is not the one of probes.jsonl"
    return text


def in_place(ll, text):
    """A check that the log-probabilities stand at the places of their bytes: the ">" that ends "<title" is sure for
    any reader of enwik8, the first byte of a title is not.  A shift by one place either way swaps the two.  Returns
    the mean probability of each."""
    assert len(ll) == len(text), "the reading has %d places, the split %d" % (len(ll), len(text))
    at = np.array([m.end() - 1 for m in re.finditer(rb"\n    <title>", text)])
    sure, first = float(np.exp(ll[at]).mean()), float(np.exp(ll[at + 1]).mean())
    assert sure > 0.9 and first < 0.5, "the probabilities are not at the places of their bytes: %.3f, %.3f" % (sure, first)
    return sure, first


def score(ll, probes):
    """For every fact: for each kind of page, whether the answer is written (in any form), whether the whole answer
    is likelier than not (in any form), and the bits of the answer in the plain form."""
    facts = collections.OrderedDict()
    for p in probes:
        seg = ll[p["at"]:p["at"] + p["length"]].astype(np.float64)
        f = facts.setdefault(p["uuid"], dict(relation=p["relation"], obj=p["obj"], in_passage=p["in_passage"],
                                             in_subject=p["in_subject"], written={}, whole={}, bits={}, bytes={}))
        c = p["cond"]
        f["written"][c] = f["written"].get(c, False) or bool((seg > HALF).all())
        f["whole"][c] = f["whole"].get(c, False) or bool(seg.sum() > HALF)
        f["written", c, p["form"]] = bool((seg > HALF).all())
        if p["form"] == "plain":
            f["bits"][c] = -seg.sum() / math.log(2)
            f["bytes"][c] = p["length"]
    return list(facts.values())


def share(facts, key, cond, only=None):
    pick = [f for f in facts if only is None or only(f)]
    return (100.0 * sum(f[key][cond] for f in pick) / len(pick), len(pick)) if pick else (float("nan"), 0)


def readings(split):
    """(label, name of the cell, library, path) for every reading of the split that is there."""
    out = []
    for path in sorted(glob.glob(os.path.join(HERE, "data", "ll", "*.%s.npy" % split))):
        cell, library = os.path.basename(path)[:-len(".%s.npy" % split)].rsplit("__", 1)
        out.append((cell, library, path))
    size = lambda r: -1 if r[1] == "none" else int(r[1].split("-")[1])
    order = {BARE: 0, MAIN: 1, DEV0: 2, DEV: 3}
    return sorted(out, key=lambda r: (order.get(r[0], 9), size(r)))


def table(split):
    probes = probes_of(split)
    text = region_of(split)
    rows, placed = {}, []
    print("%s: %d facts of %d relations" % (split, len({p["uuid"] for p in probes}), len({p["relation"] for p in probes})))
    print("  %-52s %-11s %7s %9s %7s %14s %14s   %s" % (
        "cell", "library", "closed", "sentence", "page", "page, answer", "page, answer", "bits of the answer, plain"))
    print("  %-52s %-11s %7s %9s %7s %14s %14s   %s" % ("", "", "", "", "", "in it", "not in it", "closed / sentence / page"))
    for cell, library, path in readings(split):
        ll = np.load(path)
        placed.append(in_place(ll, text))
        facts = score(ll, probes)
        inside = lambda f: f["in_passage"]
        outside = lambda f: not f["in_passage"]
        r = dict(closed=share(facts, "written", "closed"), sentence=share(facts, "written", "sentence"),
                 page=share(facts, "written", "page"), page_in=share(facts, "written", "page", inside),
                 page_out=share(facts, "written", "page", outside), facts=facts)
        rows[cell, library] = r
        bits = " / ".join("%.2f" % (sum(f["bits"][c] for f in facts) / len(facts)) for c in CONDS)
        print("  %-52s %-11s %6.1f%% %8.1f%% %6.1f%% %8.1f%% of %-4d %7.1f%% of %-4d  %s" % (
            cell, library, r["closed"][0], r["sentence"][0], r["page"][0], r["page_in"][0], r["page_in"][1],
            r["page_out"][0], r["page_out"][1], bits))
    if placed:
        print("  check: the answers stand where probes.jsonl says; in every reading the \">\" that ends \"<title\" gets "
              "%.3f or more of the probability, the first byte of a title %.3f or less" % (
                  min(s for s, _ in placed), max(f for _, f in placed)))
    return probes, rows


def whole_library(rows, cell):
    sizes = [int(lib.split("-")[1]) for c, lib in rows if c == cell and lib != "none"]
    return "size-%05d" % max(sizes) if sizes else None


def show(probes, rows, lib, n):
    """The first n facts of the test, each page of theirs: what the main cell with the whole library and its control
    give to every byte of the answer."""
    lls = {}
    for (cell, library), label in (((MAIN, lib), "library"), ((BARE, "none"), "no library")):
        lls[label] = np.load(os.path.join(HERE, "data", "ll", "%s__%s.test.npy" % (cell, library)))
    seen = []
    for p in probes:
        if p["uuid"] not in seen:
            seen.append(p["uuid"])
    for uuid in seen[:n]:
        mine = [p for p in probes if p["uuid"] == uuid]
        print("   %s | %s | %s%s" % (mine[0]["relation"], mine[0]["sub"], mine[0]["obj"],
                                    "" if mine[0]["in_passage"] else "   (the page does not hold the answer)"))
        for p in mine:
            for label, ll in lls.items():
                seg = np.exp(ll[p["at"]:p["at"] + p["length"]].astype(np.float64))
                print("      %-8s %-5s %-10s %s  %s" % (p["cond"], p["form"], label, "written" if (seg > 0.5).all() else "-      ",
                                                       " ".join("%.2f" % v for v in seg)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", type=int, default=0)
    args = ap.parse_args()
    probes, rows = table("test")
    lib = whole_library(rows, MAIN)
    assert lib is not None and (BARE, "none") in rows, "the readings of the main cell and of its control are needed"
    main_, bare = rows[MAIN, lib], rows[BARE, "none"]
    print()
    a, n = main_["page_in"]
    word = "reads a page" if a >= 50 else "reads a page in part" if a >= 20 else "does not read a page"
    print("A: with the page of the subject before the question the cell with the whole library (%s) writes the answer "
          "of %.1f %% of the %d facts whose page holds it -- it %s (the control without a library: %.1f %%)" % (
              lib, a, n, word, bare["page_in"][0]))
    b = main_["sentence"][0]
    word = "reads a sentence" if b >= 50 else "reads a sentence in part" if b >= 20 else "does not read a sentence"
    print("B: with one sentence that states the fact before the question: %.1f %% of the %d facts -- it %s (the "
          "control without a library: %.1f %%)" % (b, main_["sentence"][1], word, bare["sentence"][0]))
    c, c0 = main_["closed"][0], bare["closed"][0]
    word = "the library answers facts" if c - c0 >= 10 else "the library answers a small part of the facts" \
        if c - c0 >= 3 else "the library does not answer facts"
    print("C: closed book: %.1f %% with the whole library, %.1f %% without one (%+.1f points) -- %s" % (c, c0, c - c0, word))
    print("D (for reading): closed book by the size of the library, main cell: " + ", ".join(
        "%s %.1f %%" % (l, r["closed"][0]) for (cell, l), r in rows.items() if cell == MAIN))
    facts = main_["facts"]
    by_rel = collections.defaultdict(list)
    for f in facts:
        by_rel[f["relation"]].append(f)
    common = sum(collections.Counter(f["obj"] for f in fs).most_common(1)[0][1] for fs in by_rel.values())
    print("   a guesser that names the commonest answer of each relation: %.1f %% of the facts; the answer stands in "
          "the subject for %.1f %%" % (100.0 * common / len(facts), 100.0 * sum(f["in_subject"] for f in facts) / len(facts)))
    for key, label in (("written", "written"), ("whole", "the whole answer likelier than not")):
        print("   %s, main cell with the whole library: closed %.1f %%, sentence %.1f %%, page %.1f %%" % (
            label, share(facts, key, "closed")[0], share(facts, key, "sentence")[0], share(facts, key, "page")[0]))
    for c, forms in (("closed", ("plain", "link")), ("page", ("plain", "link"))):
        print("   %s by form, main cell with the whole library: %s" % (c, ", ".join(
            "%s %.1f %%" % (form, 100.0 * sum(f["written", c, form] for f in facts) / len(facts)) for form in forms)))
    print("   by relation, main cell with the whole library (facts: closed / sentence / page / page with the answer in it):")
    for rel in sorted(by_rel):
        fs = by_rel[rel]
        inside = [f for f in fs if f["in_passage"]]
        print("     %-6s %3d: %5.1f %% / %5.1f %% / %5.1f %% / %s" % (
            rel, len(fs), share(fs, "written", "closed")[0], share(fs, "written", "sentence")[0],
            share(fs, "written", "page")[0],
            ("%5.1f %% of %d" % (share(inside, "written", "page")[0], len(inside))) if inside else "-"))
    if args.show:
        print("   the first %d facts of the test, the probability of each byte of the answer:" % args.show)
        show(probes, rows, lib, args.show)
    print()
    table("valid")


if __name__ == "__main__":
    main()
