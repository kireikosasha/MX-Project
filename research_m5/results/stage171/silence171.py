"""Stage 171, the notebook: the question alone on the page a search found first, and silence by a judge kept apart.

sole8 (text168.py of stage 168) holds every real question alone under the paragraph a search with no weights found
first for it among all the paragraphs of SQuAD.  The device reads it (point148.py read); the reference, when it has
read it, stands beside (gpt162.sole.jsonl of tune162.py).  Then the judge -- a second reader taught (found in stage
158, deed in stage 172) to
know a page without the answer, standing on the first reading it was taught on -- gives its weight of "none of them"
where the answer begins; where that weight is above a half the device does not answer (the rule M of stage 169).
The reader as its own judge is printed beside it.

"Written": the device gives every byte of the answer more than a half; the reference gives every token of it more
than a half.

    python silence171.py --data T --first FIRST.pt --again READY.pt --counts word-counts.npz \\
        [--judge found.pt --judge-first whole-6.pt] [--some]

T holds sole-probes.jsonl, states/sole, ll/READY.sole.npy and, when the reference has read, gpt162.sole.jsonl.
--some (a trial): the numbers do not count.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage169"))
sys.path.insert(0, os.path.join(HERE, "..", "stage162"))
import decide169 as J  # noqa: E402  (it puts the stages it needs on the path)
import decide162  # noqa: E402
import point146  # noqa: E402
import states144  # noqa: E402

D = J.D
# on the processor with the library of 900 MB: the judge -> (its stage, the reader -> the half -> (the share of the
# questions answered, written among those, written among all)).  found stands on whole-6 (stage 169), deed on first5
# (stage 172)
SEEN = {
    "found": (169, {
        "five": {"dev": (67.1, 30.4, 21.8), "test": (70.9, 29.6, 22.3)},
        "shuf5": {"dev": (67.1, 33.7, 25.4), "test": (70.9, 31.7, 24.3)},
    }),
    "deed": (172, {
        "shuf5": {"dev": (75.7, 31.9, 25.4), "test": (77.8, 29.8, 24.3)},
    }),
}
# the reference of stage 165 (GPT-2 small after a school with no hint of the place) on sole8, read in stage 168
REFERENCE = "the reference on the processor: taught with no hint of the place (stage 165) the test half 24.7 %, " \
            "the dev half 27.2 %"


def silence(got, none, rows):
    """The words of silence by one judge on the pages of one half."""
    key = lambda p: (p["uuid"], p["cond"])
    quiet = [p for p in rows if none[key(p)] > 0.5]
    loud = [p for p in rows if not none[key(p)] > 0.5]
    wrong = sum(not p["inside"] for p in rows)
    every, some = J.written(got, rows), J.written(got, loud)
    return ("the device answers %d questions of %d (%.1f %%) and writes %.1f %% of them; of all the questions it "
            "writes %.1f %%; %d written answers are lost; it leaves %d pages, %.1f %% of them have no answer, that is "
            "%.1f %% of the pages without the answer" % (
                len(loud), len(rows), 100.0 * len(loud) / max(len(rows), 1), 100.0 * sum(some) / max(len(loud), 1),
                100.0 * sum(every) / max(len(rows), 1), sum(J.written(got, quiet)), len(quiet),
                100.0 * float(np.mean([not p["inside"] for p in quiet])) if quiet else 0.0,
                100.0 * sum(not p["inside"] for p in quiet) / max(wrong, 1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="sole-probes.jsonl, states/sole, ll, gpt162.sole.jsonl")
    ap.add_argument("--first", required=True, help="the first reading of the device")
    ap.add_argument("--again", required=True, help="the second reader of the device")
    ap.add_argument("--counts", required=True)
    ap.add_argument("--judge", default="", help="the judge: a second reader taught to know a page without the answer")
    ap.add_argument("--judge-first", default="", help="the first reading the judge stands on")
    ap.add_argument("--some", action="store_true", help="a trial: the numbers do not count")
    args = ap.parse_args()
    name = os.path.basename(args.again)
    name = name[:-3] if name.endswith(".pt") else name
    with open(os.path.join(args.data, "sole-probes.jsonl")) as fh:
        probes = [json.loads(x) for x in fh]
    assert probes and all(p["cond"] == "sole" for p in probes)
    points = states144.load(os.path.join(args.data, "states", "sole"))
    words = point146.Words(points, point146.counts_of(args.counts))
    head = point146.head_of(args.first)[0]
    got = D.read(args.again, head, [(points, words, probes, np.load(os.path.join(args.data, "ll", "%s.sole.npy" % name)))])
    none = {"itself": {k: v[2] for k, v in got.items()}}
    if args.judge and args.judge_first:
        judge_head = head if os.path.abspath(args.judge_first) == os.path.abspath(args.first) else \
            point146.head_of(args.judge_first)[0]
        none["the judge"] = J.judge_of(args.judge, judge_head, points, words, probes)
    del points, words
    mine = {k: (bool(v[1]), float(v[0])) for k, v in got.items()}
    theirs = decide162.gpt_of(os.path.join(args.data, "gpt162.sole.jsonl"), True)
    halves = [(part, [p for p in probes if p["part"] == part]) for part in ("dev", "test")]

    print("The question alone on the page a search found first (sole8 of stage 168)")
    for part, rows in halves:
        if not rows:
            continue
        said = decide162.line(mine, theirs, [(p["uuid"], "sole") for p in rows], True)[0]
        print("    the %s half, %d answers, the answer stands in the page of %.1f %% of them: %s" % (
            part, len(rows), 100.0 * float(np.mean([p["inside"] for p in rows])), said))
    print("    on the processor (stage 168, the library of 900 MB): shuf5 on first5 the test half 24.3 %, the dev half "
          "25.4 %; five on whole-6 22.3 % and 21.8 %")
    print("    " + REFERENCE)
    if "the judge" in none:
        print("Silence by a judge kept apart (%s on %s): where its weight of \"none of them\" is above a half the "
              "device does not answer" % tuple(os.path.basename(p)[:-3] for p in (args.judge, args.judge_first)))
    else:
        print("No judge is given: the reader as its own judge only")
    for who in ("the judge", "itself"):
        if who not in none:
            continue
        for part, rows in halves:
            if rows:
                print("    %s, the %s half: %s" % ("the judge" if who == "the judge" else "the reader as its own judge",
                                                   part, silence(got, none[who], rows)))
    judge = os.path.basename(args.judge)
    stage, seen = SEEN.get(judge[:-3] if judge.endswith(".pt") else judge, (0, {}))
    if name in seen and "the judge" in none:
        print("    on the processor (stage %d, the library of 900 MB, %s): the test half -- answers %.1f %% of the "
              "questions, writes %.1f %% of them against %.1f %% of all; the dev half -- %.1f %%, %.1f %% against "
              "%.1f %%" % ((stage, name) + seen[name]["test"] + seen[name]["dev"]))
    if args.some:
        print("    a trial: the numbers do not count")


if __name__ == "__main__":
    main()
