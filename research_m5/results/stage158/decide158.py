"""Stage 158: the answers by the rules of README.  Two second readers on the first reading whole-6: three (stage 155:
taught on three school texts, the page of every question given) and found (this stage: the third text is replaced by
found pages -- the questions written after the paragraph the search finds, right or not).  Both read find8 of stage
156 (the page given, the page found among all of SQuAD, among the articles of the questions) and more8 (the page the
search puts second).

  knowing   where an answer begins the pointer leaves a weight to "none of the candidates" -- to the cell.  Does a
            page without the answer get more of it than the page of the question?
  the loop  the device reads the pages in the order of the search and takes the first one where that weight is below
            a threshold (the first page if there is none); the threshold is chosen on the dev half.

    python decide158.py --part dev
    python decide158.py            # the test half and the rules
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for stage in ("stage156", "stage148", "stage146", "stage145", "stage144"):
    sys.path.insert(0, os.path.join(HERE, "..", stage))
import decide144  # noqa: E402
import point146  # noqa: E402
import point148  # noqa: E402
import states144  # noqa: E402
from decide145 import HALF, LN2  # noqa: E402
from look156 import apart  # noqa: E402

POINTERS = os.path.join(HERE, "..", "..", "colab", "pointers")
WAYS = (("given", "the paragraph of the question is given"),
        ("all", "the paragraph is found among all the paragraphs of SQuAD"),
        ("valid", "the paragraph is found among the paragraphs of the articles of the dev set"))
RANKS = ("all", "second", "third")  # the pages of a question in the order of the search; more8 says how many
TAUS = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 2.0)  # 2.0: always the first page


def read(path, head, texts):
    """For every answer of every text, by (uuid, cond): the logarithm of what the device gives the answer, whether it
    is written (every byte more than a half), the weight of "none of them" where it begins after both readings,
    whether the first choice is its first word."""
    reader, kept = point148.again_of(path)
    out = {}
    for points, words, probes, ll in texts:
        sums = decide144.sums_of(ll, probes)
        seen = point148.look(head, reader, points, words, probes, kept["tau"])[1]
        for p in probes:
            k = (p["uuid"], p["cond"])
            out[k] = (float(sums[k].sum()), bool((sums[k] > HALF).all()), float(seen[k][0]), bool(seen[k][2]))
    return out


def numbers(got, probes):
    """Written, the bits of an answer, the first choice (of the answers that begin with a word)."""
    rows = [got[(p["uuid"], p["cond"])] for p in probes]
    wordy = [got[(p["uuid"], p["cond"])] for p in probes if point146.IS_WORD[p["obj"].encode()[0]]]
    return (100.0 * float(np.mean([r[1] for r in rows])), -float(np.mean([r[0] for r in rows])) / LN2,
            100.0 * float(np.mean([r[3] for r in wordy])))


def show(label, line):
    return "    %-44s written %5.1f %%; the answer costs %5.2f bits; the first choice is the first word of the answer " \
           "at %5.1f %%" % ((label,) + line)


def loop(got, by, uuids, order, tau):
    """The pages a device takes: the first one in the order of the search where the weight of "none of them" is
    below tau, the first page if there is none."""
    out = []
    for u in uuids:
        k = next((i for i, cond in enumerate(order) if got[(u, cond)][2] < tau), 0)
        out.append(by[(u, order[k])])
    return out


def oracle(by, uuids, order):
    """The first page in the order of the search that has the answer in it, the first page if there is none."""
    return [by[(u, order[next((i for i, cond in enumerate(order) if by[(u, cond)]["inside"]), 0)])] for u in uuids]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="test", choices=("test", "dev"))
    ap.add_argument("--data", default=os.path.join(HERE, "data"))
    ap.add_argument("--find", default=os.path.join(HERE, "..", "stage156", "data"), help="the data of stage 156")
    ap.add_argument("--first", default=os.path.join(POINTERS, "whole-6.pt"))
    ap.add_argument("--three", default=os.path.join(HERE, "..", "stage155", "data", "heads", "three.pt"))
    ap.add_argument("--counts", default=os.path.join(HERE, "..", "stage146", "data", "word-counts.npz"))
    args = ap.parse_args()
    readers = (("three", args.three), ("found", os.path.join(args.data, "heads", "found.pt")))
    with open(os.path.join(args.find, "find-probes.jsonl")) as fh:
        find = list(map(json.loads, fh))
    with open(os.path.join(args.data, "more-probes.jsonl")) as fh:
        more = list(map(json.loads, fh))
    counts = point146.counts_of(args.counts)
    head = point146.head_of(args.first)[0]
    states = ((os.path.join(args.find, "states", "find"), find, "find"),
              (os.path.join(args.data, "states", "more"), more, "more"))
    got, cell = {name: {} for name, _ in readers}, {}
    for folder, probes, text in states:
        points = states144.load(folder)
        words = point146.Words(points, counts)
        for k, v in decide144.sums_of(points.ll, probes).items():
            cell[k] = float(v.sum())
        for name, path in readers:
            ll = np.load(os.path.join(args.data, "ll", "%s.%s.npy" % (name, text)))
            got[name].update(read(path, head, [(points, words, probes, ll)]))
        del points, words
    by = {(p["uuid"], p["cond"]): p for p in find + more}
    order = tuple(c for c in RANKS if c == "all" or any(p["cond"] == c for p in more))
    mine = [p for p in find if p["part"] == args.part]
    for way, said in WAYS:
        probes = [p for p in mine if p["cond"] == way]
        print("%s: %d answers of the %s half; the paragraph of the question for %.1f %%, a paragraph with the answer "
              "in it for %.1f %%" % (said, len(probes), args.part, 100.0 * np.mean([p["found"] for p in probes]),
                                    100.0 * np.mean([p["inside"] for p in probes])))
        for name, _ in readers:
            print(show(name, numbers(got[name], probes)))
    for cond in order[1:]:
        probes = [p for p in more if p["part"] == args.part and p["cond"] == cond]
        print("the %s paragraph the search finds among all of SQuAD: %d answers of the %s half; the paragraph of the "
              "question for %.1f %%, a paragraph with the answer in it for %.1f %%" % (
                  cond, len(probes), args.part, 100.0 * np.mean([p["found"] for p in probes]),
                  100.0 * np.mean([p["inside"] for p in probes])))
        for name, _ in readers:
            print(show(name, numbers(got[name], probes)))

    probes = [p for p in mine if p["cond"] == "all"]
    right = [p for p in probes if p["found"]]
    wrong = [p for p in probes if not p["inside"]]
    key = lambda p: (p["uuid"], p["cond"])
    print("knowing (the page found among all of SQuAD, the %s half): %d pages of the question, %d pages without the "
          "answer" % (args.part, len(right), len(wrong)))
    knows, over = {}, {}
    for name, _ in readers:
        a = np.array([got[name][key(p)][2] for p in right])
        b = np.array([got[name][key(p)][2] for p in wrong])
        paid = -float(np.mean([got[name][key(p)][0] for p in wrong])) / LN2
        alone = -float(np.mean([cell[key(p)] for p in wrong])) / LN2
        knows[name], over[name] = 100.0 * apart(a, b), paid - alone
        print("    %-8s the weight of \"none of them\" where the answer begins: the middle one is %.3f on the pages of "
              "the question (above a half at %.1f %%) and %.3f on the pages without the answer (above a half at "
              "%.1f %%); a page without the answer gets more of it at %.1f %%; there the answer costs %.2f bits, the "
              "cell alone %.2f (%+.2f)" % (name, np.median(a), 100.0 * (a > 0.5).mean(), np.median(b),
                                          100.0 * (b > 0.5).mean(), knows[name], paid, alone, over[name]))

    uuids = {part: [p["uuid"] for p in find if p["part"] == part and p["cond"] == "all"] for part in ("dev", "test")}
    one, many = {}, {}
    print("the loop (the first of up to %d pages where the weight of \"none of them\" is below a threshold; the "
          "threshold is chosen on the dev half%s)" % (len(order), ", so here it is seen on the answers it was chosen by"
                                                     if args.part == "dev" else ""))
    for name, _ in readers:
        marks = []
        for tau in TAUS:
            line = numbers(got[name], loop(got[name], by, uuids["dev"], order, tau))
            marks.append((line[0], -line[1], -tau, tau))
        tau = max(marks)[3]
        first = [by[(u, "all")] for u in uuids[args.part]]
        took = loop(got[name], by, uuids[args.part], order, tau)
        one[name], many[name] = numbers(got[name], first), numbers(got[name], took)
        later = [p for p in took if p["cond"] != "all"]
        print("    %s, the threshold %s:" % (name, "none (always the first page)" if tau > 1 else "%.2f" % tau))
        print(show("  the first page", one[name]))
        print(show("  up to %d pages" % len(order), many[name]) + "; %d answers are taken from a later page, the answer stands "
              "in %d of those; the answer stands in %.1f %% of the pages taken (%.1f %% of the first pages)" % (
                  len(later), sum(p["inside"] for p in later), 100.0 * np.mean([p["inside"] for p in took]),
                  100.0 * np.mean([p["inside"] for p in first])))
        print(show("  if it took the first page with the answer", numbers(got[name], oracle(by, uuids[args.part], order))))
    if args.part != "test":
        return
    print("The rules of README (the test half of the real questions, the library of 900 MB)")
    word = ("the device knows a page without the answer" if knows["found"] >= 85 else
            "the device does not know a page without the answer" if knows["found"] < 75 else
            "the device knows a half of the pages without the answer")
    print("  K: a page without the answer gets more of the weight of \"none of them\" than a page of the question at "
          "%.1f %% (three: %.1f %%): %s" % (knows["found"], knows["three"], word))
    word = ("the device is silent on a page without the answer" if over["found"] <= 1.5 else
            "the device is not silent on a page without the answer" if over["found"] >= 4 else
            "the device is silent by a half")
    print("  S: on a page without the answer the answer costs %+.2f bits more than with the cell alone (three: "
          "%+.2f): %s" % (over["found"], over["three"], word))
    given = [p for p in mine if p["cond"] == "given"]
    a, b = numbers(got["found"], given), numbers(got["three"], given)
    diff = a[0] - b[0]
    word = ("the school of found pages costs the reading" if diff <= -1.5 else
            "the school of found pages costs the reading nothing" if diff > -0.5 else
            "the school of found pages costs the reading a little")
    print("  C: with the paragraph given found writes %.1f %% of the answers and three %.1f %% (%+.1f), the answer "
          "costs %.2f bits against %.2f: %s" % (a[0], b[0], diff, a[1], b[1], word))
    diff = many["found"][0] - one["found"][0]
    word = ("the next page helps" if diff >= 1.5 else "the next page does not help" if diff < 0.5 else
            "the next page helps a little")
    print("  L: with up to %d pages found writes %.1f %% of the answers, with the first page %.1f %% (%+.1f); the "
          "answer costs %.2f bits against %.2f; three: %.1f %% against %.1f %% (%+.1f): %s" % (
              len(order), many["found"][0], one["found"][0], diff, many["found"][1], one["found"][1], many["three"][0],
              one["three"][0], many["three"][0] - one["three"][0], word))


if __name__ == "__main__":
    main()
