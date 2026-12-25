"""Stage 161: the answers by the rule of README.  study8 (text161.py): every question of the test half alone on its
page -- with nothing above it (alone) and with up to four holes of the paragraph above it (holes).  Read by the ready
device (the cell with the library of 900 MB, whole-6, five) and, when stage 160 left one, by the second reader that
was taught on holes too (holes of stage 160).  Beside them: the same questions in the layout of the school (find8 of
stage 156, the page given), where the questions and the answers of people stand above a question.

    python decide161.py
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage158"))
import decide158 as D  # noqa: E402  (it puts the stages it needs on the path)
import decide144  # noqa: E402
import point146  # noqa: E402
import states144  # noqa: E402

R = os.path.join(HERE, "..")
CONDS = ("alone", "holes")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "data"))
    ap.add_argument("--first", default=os.path.join(D.POINTERS, "whole-6.pt"))
    ap.add_argument("--counts", default=os.path.join(R, "stage146", "data", "word-counts.npz"))
    ap.add_argument("--find", default=os.path.join(R, "stage156", "data"))
    ap.add_argument("--taught", default=os.path.join(R, "stage160", "data", "heads", "holes.pt"))
    args = ap.parse_args()
    with open(os.path.join(args.data, "study-probes.jsonl")) as fh:
        probes = [json.loads(l) for l in fh]
    with open(os.path.join(args.find, "find-probes.jsonl")) as fh:
        given = [p for p in map(json.loads, fh) if p["cond"] == "given" and p["part"] == "test"]
    usual = decide144.sums_of(np.load(os.path.join(args.find, "ll", "five.find.npy"), mmap_mode="r"), given)
    usual = {u: bool((s > D.HALF).all()) for (u, _), s in usual.items()}
    by = {c: [p for p in probes if p["cond"] == c] for c in CONDS}
    assert [p["uuid"] for p in by["alone"]] == [p["uuid"] for p in by["holes"]] and len(by["alone"]) == len(usual)
    counts = point146.counts_of(args.counts)
    head = point146.head_of(args.first)[0]
    points = states144.load(os.path.join(args.data, "states", "study"))
    words = point146.Words(points, counts)
    readers = [("five", os.path.join(D.POINTERS, "five.pt"), os.path.join(args.data, "ll", "five.study.npy"))]
    if os.path.exists(args.taught) and os.path.exists(os.path.join(args.data, "ll", "holes.study.npy")):
        readers.append(("holes", args.taught, os.path.join(args.data, "ll", "holes.study.npy")))
    share = lambda rows: 100.0 * float(np.mean(rows)) if len(rows) else float("nan")
    lines = {}
    for name, path, ll in readers:
        got = D.read(path, head, [(points, words, probes, np.load(ll))])
        print("%s reads study8: %d questions of the test half, each alone on its page" % (name, len(by["alone"])))
        for c in CONDS:
            lines[(name, c)] = D.numbers(got, by[c])
            print(D.show({"alone": "nothing above the question", "holes": "holes of the paragraph above it"}[c],
                         lines[(name, c)]))
        w = {c: {p["uuid"]: got[(p["uuid"], c)][1] for p in by[c]} for c in CONDS}
        both = sum(w["alone"][u] and w["holes"][u] for u in w["alone"])
        print("    of the %d answers written with nothing above %d are written with the holes above too; %d are written "
              "only with the holes" % (sum(w["alone"].values()), both, sum(w["holes"].values()) - both))
        if name == "five":
            print("    the same questions in the layout of the school (the questions of people above; stage 156): "
                  "written %.1f %%" % share(list(usual.values())))
        for nth in range(5):
            some = [p["uuid"] for p in by["alone"] if p["nth"] == nth]
            print("    the question stands %d on its page in the school (%3d): written alone %5.1f %%, with holes "
                  "%5.1f %%, in the layout of the school %5.1f %%" % (
                      nth + 1, len(some), share([w["alone"][u] for u in some]), share([w["holes"][u] for u in some]),
                      share([usual[u] for u in some])))
        for said, pick in (("no hole stands above the question", lambda p: p["holes"] == 0),
                           ("one to three holes", lambda p: 1 <= p["holes"] <= 3),
                           ("four holes", lambda p: p["holes"] == 4),
                           ("a hole has the answer or a part of it", lambda p: p["hit"]),
                           ("no hole has it", lambda p: p["holes"] > 0 and not p["hit"])):
            some = [p["uuid"] for p in by["holes"] if pick(p)]
            print("    %-38s (%4d): written alone %5.1f %%, with holes %5.1f %%" % (
                said, len(some), share([w["alone"][u] for u in some]), share([w["holes"][u] for u in some])))
    a, b = lines[("five", "holes")], lines[("five", "alone")]
    diff = a[0] - b[0]
    word = ("exercises on the page help the reading" if diff >= 1.5 else
            "exercises on the page do not help the reading" if diff < 0.5 else
            "exercises on the page help the reading a little")
    print("The rule of README (the ready device: whole-6 and five; the library of 900 MB; the test half)")
    print("  P: with the holes of the paragraph above the question the device writes %.1f %% of the answers, with "
          "nothing above it %.1f %% (%+.1f); the answer costs %.2f bits against %.2f; the first choice is right at "
          "%.1f %% against %.1f %% (%+.1f): %s" % (a[0], b[0], diff, a[1], b[1], a[2], b[2], a[2] - b[2], word))
    if ("holes", "holes") in lines:
        c, d = lines[("holes", "holes")], lines[("holes", "alone")]
        print("     the reader taught on holes too (stage 160): %.1f %% against %.1f %% (%+.1f); %.2f bits against "
              "%.2f; the first choice %.1f %% against %.1f %% (%+.1f)" % (
                  c[0], d[0], c[0] - d[0], c[1], d[1], c[2], d[2], c[2] - d[2]))


if __name__ == "__main__":
    main()
