"""Stage 162: the answers by the rules of README.  The device (the cell with the library of 900 MB, whole-6, five;
2.59 million weights) and the reference (GPT-2 small after the school of stage 145, tune162.py; 124 million weights)
read the same answers:

    school   the layout of the school: up to five questions on a page (the device: find8 of stage 156, the page given)
    alone    every question alone on its page (alone8, text162.py)
    find     the page a search found (find8 of stage 156: among all the paragraphs of SQuAD, among the articles of
             the questions)
    edit     the page that was edited (edit8 of stage 159: as it is, the answer of another question, a made string)
    study    holes of the paragraph above the question (study8 of stage 161), when both have read it

"Written": the device gives every byte of the answer more than a half; the reference gives every token of it more
than a half.

    python decide162.py
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage158"))
import decide158 as D  # noqa: E402  (it puts the stages it needs on the path)
import decide144  # noqa: E402

R = os.path.join(HERE, "..")
HALF = math.log(0.5)
LN2 = math.log(2.0)


def device_of(ll, probes):
    """(uuid, cond) -> (written, the logarithm of what the answer gets)."""
    sums = decide144.sums_of(np.load(ll, mmap_mode="r"), probes)
    return {k: (bool((s > D.HALF).all()), float(s.sum())) for k, s in sums.items()}


def gpt_of(path):
    """(uuid, cond) -> (written, the logarithm, greedy)."""
    with open(path) as fh:
        return {(r["uuid"], r["cond"]): (r["least"] > HALF, r["sum"], bool(r["greedy"])) for r in map(json.loads, fh)}


def line(dev, gpt, keys):
    share = lambda rows: 100.0 * float(np.mean(rows))
    return ("the device writes %5.1f %% (%5.2f bits); the reference writes %5.1f %% (%5.2f bits; greedy %5.1f %%)" % (
        share([dev[k][0] for k in keys]), -float(np.mean([dev[k][1] for k in keys])) / LN2,
        share([gpt[k][0] for k in keys]), -float(np.mean([gpt[k][1] for k in keys])) / LN2,
        share([gpt[k][2] for k in keys])),
        share([gpt[k][0] for k in keys]) - share([dev[k][0] for k in keys]),
        share([dev[k][0] for k in keys]), share([gpt[k][0] for k in keys]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "data"))
    args = ap.parse_args()
    load = lambda path: [json.loads(l) for l in open(path)]
    gpt = lambda name: gpt_of(os.path.join(args.data, "gpt162.%s.jsonl" % name))
    find = load(os.path.join(R, "stage156", "data", "find-probes.jsonl"))
    found = device_of(os.path.join(R, "stage156", "data", "ll", "five.find.npy"), find)
    out = {}

    # the layout of the school
    school = gpt("school")
    school = {(u, "given"): v for (u, _), v in school.items()}
    print("The layout of the school (up to five questions on a page; the page given)")
    for part in ("dev", "test"):
        keys = [(p["uuid"], "given") for p in find if p["cond"] == "given" and p["part"] == part]
        said, diff, a, b = line(found, school, keys)
        out[("school", part)] = (diff, a, b)
        print("    the %s half, %d answers: %s" % (part, len(keys), said))
    print("    stage 149 (the same teaching): the test half 37.7 %, greedy 47.6 %; the dev half 40.0 %, greedy 50.3 %")

    # the question alone
    alone = load(os.path.join(args.data, "alone-probes.jsonl"))
    mine, theirs = device_of(os.path.join(args.data, "ll", "five.alone.npy"), alone), gpt("alone")
    print("The question alone on its page")
    for part in ("dev", "test"):
        rows = [p for p in alone if p["part"] == part]
        said, diff, a, b = line(mine, theirs, [(p["uuid"], "alone") for p in rows])
        out[("alone", part)] = (diff, a, b)
        print("    the %s half, %d answers: %s" % (part, len(rows), said))
        for nth in range(5):
            some = [(p["uuid"], "alone") for p in rows if p["nth"] == nth]
            print("        the question stands %d on its page in the school (%3d): %s" % (
                nth + 1, len(some), line(mine, theirs, some)[0]))
    rows = [(p["uuid"], "alone") for p in alone]
    print("    both halves, %d answers: %s" % (len(rows), line(mine, theirs, rows)[0]))
    for said, pick in (("the first on its page in the school", lambda p: p["nth"] == 0),
                       ("below other questions in the school", lambda p: p["nth"] > 0)):
        some = [(p["uuid"], "alone") for p in alone if pick(p)]
        print("        %s (%4d): %s" % (said, len(some), line(mine, theirs, some)[0]))

    # the page a search found
    theirs = gpt("find")
    print("The page a search found (up to five questions on a page, as in stage 156)")
    for cond, said in (("all", "among all the paragraphs of SQuAD"), ("valid", "among the articles of the questions")):
        for part in ("dev", "test"):
            rows = [p for p in find if p["cond"] == cond and p["part"] == part]
            text, diff, a, b = line(found, theirs, [(p["uuid"], cond) for p in rows])
            out[(cond, part)] = (diff, a, b)
            print("    %s, the %s half, %d answers: %s" % (said, part, len(rows), text))
            for name, pick in (("the paragraph of the question was found", lambda p: p["found"]),
                               ("another paragraph", lambda p: not p["found"])):
                some = [(p["uuid"], cond) for p in rows if pick(p)]
                print("        %s (%4d): %s" % (name, len(some), line(found, theirs, some)[0]))

    # the page that was edited
    edit = load(os.path.join(R, "stage159", "data", "edit-probes.jsonl"))
    mine, theirs = device_of(os.path.join(R, "stage159", "data", "ll", "five.edit.npy"), edit), gpt("edit")
    print("The page that was edited (the test half, every question alone on its page)")
    shares = {}
    for cond in ("plain", "swap", "made"):
        rows = [(p["uuid"], cond) for p in edit if p["cond"] == cond]
        text, _, a, b = line(mine, theirs, rows)
        shares[cond] = (a, b)
        print("    %-5s, %d answers: %s" % (cond, len(rows), text))

    # holes above the question
    study = os.path.join(R, "stage161", "data")
    if os.path.exists(os.path.join(args.data, "gpt162.study.jsonl")) and os.path.exists(
            os.path.join(study, "ll", "five.study.npy")):
        rows = [p for p in load(os.path.join(study, "study-probes.jsonl")) if p["cond"] == "holes"]
        mine, theirs = device_of(os.path.join(study, "ll", "five.study.npy"), rows), gpt("study")
        print("Holes of the paragraph above the question (stage 161; the test half)")
        print("    %d answers: %s" % (len(rows), line(mine, theirs, [(p["uuid"], "holes") for p in rows])[0]))

    word = lambda diff, level, better, little: level if diff < 3.0 else better if diff >= 6.0 else little
    print("The rules of README (the test half)")
    d, a, b = out[("alone", "test")]
    print("  G: alone on its page the device writes %.1f %% of the answers and the reference %.1f %% (%+.1f for the "
          "reference; in the layout of the school %+.1f): %s" % (
              a, b, d, out[("school", "test")][0],
              word(d, "alone, the device reads level with the reference", "the reference reads better alone too",
                   "alone, the reference reads a little better")))
    print("     the dev half: %.1f %% and %.1f %% (%+.1f; in the layout of the school %+.1f)" % (
        out[("alone", "dev")][1], out[("alone", "dev")][2], out[("alone", "dev")][0], out[("school", "dev")][0]))
    d, a, b = out[("all", "test")]
    print("  F: with the page found among all the paragraphs of SQuAD the device writes %.1f %% and the reference "
          "%.1f %% (%+.1f for the reference): %s" % (
              a, b, d, word(d, "on a found page the device reads level with the reference",
                            "on a found page the reference reads better",
                            "on a found page the reference reads a little better")))
    print("     the dev half: %.1f %% and %.1f %% (%+.1f); among the articles of the questions, the test half: %.1f %% "
          "and %.1f %% (%+.1f)" % (out[("all", "dev")][1], out[("all", "dev")][2], out[("all", "dev")][0],
                                   out[("valid", "test")][1], out[("valid", "test")][2], out[("valid", "test")][0]))
    ratio = shares["swap"][1] / shares["plain"][1] if shares["plain"][1] else float("nan")
    print("  E: the reference writes %.1f %% of the answers swapped in and %.1f %% of the answers of the page as it is "
          "(%.2f of it; the device %.2f); made strings %.1f %% (%.2f; the device %.2f): %s" % (
              shares["swap"][1], shares["plain"][1], ratio, shares["swap"][0] / shares["plain"][0],
              shares["made"][1], shares["made"][1] / shares["plain"][1], shares["made"][0] / shares["plain"][0],
              "the reference follows the page too" if ratio >= 0.85 else
              "the reference does not follow the page" if ratio < 0.6 else "the reference follows the page by a half"))


if __name__ == "__main__":
    main()
