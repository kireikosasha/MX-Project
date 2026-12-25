"""After stage 159, a look (not a rule): by the place a question has on its page in the school, how many answers are
written by the device (whole-6 and five, the page given, find8 of stage 156) and by GPT-2 small after the same school
(stage 149).  Both read the layout of the school: a question that is not the first on its page stands below the
questions and the answers of people.

    python place159.py
"""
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


def main():
    with open(os.path.join(R, "stage149", "data", "gpt149-gpt2.jsonl")) as fh:
        gpt = {r["uuid"]: r for r in map(json.loads, fh)}
    with open(os.path.join(R, "stage156", "data", "find-probes.jsonl")) as fh:
        given = [p for p in map(json.loads, fh) if p["cond"] == "given"]
    sums = decide144.sums_of(np.load(os.path.join(R, "stage156", "data", "ll", "five.find.npy"), mmap_mode="r"), given)
    mine = {p["uuid"]: bool((sums[(p["uuid"], "given")] > D.HALF).all()) for p in given}
    share = lambda rows: 100.0 * float(np.mean(rows))
    line = lambda ids: "the device writes %5.1f %%; GPT-2 small writes %5.1f %% (greedy %5.1f %%)" % (
        share([mine[u] for u in ids]), share([gpt[u]["least"] > math.log(0.5) for u in ids]),
        share([gpt[u]["greedy"] for u in ids]))
    for said, parts in (("the dev half", ("dev",)), ("the test half", ("test",)), ("both halves", ("dev", "test"))):
        rows = [p for p in given if p["part"] in parts]
        print("%s, %d questions: %s" % (said, len(rows), line([p["uuid"] for p in rows])))
        for nth in range(5):
            some = [p["uuid"] for p in rows if p["nth"] == nth]
            print("    the question stands %d on its page (%3d): %s" % (nth + 1, len(some), line(some)))
        later = [p["uuid"] for p in rows if p["nth"] > 0]
        print("    it stands below other questions   (%4d): %s" % (len(later), line(later)))


if __name__ == "__main__":
    main()
