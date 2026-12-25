"""After stage 159, a look (not a rule): the questions of edit8 stand alone on their pages; how many of the same
questions are written in the usual layout, where a page holds up to five questions (find8 of stage 156, the page
given), by the place the question had on its page.

    python same159.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage158"))
import decide158 as D  # noqa: E402  (it puts the stages it needs on the path)
import decide144  # noqa: E402

R = os.path.join(HERE, "..")


def main():
    with open(os.path.join(HERE, "data", "edit-probes.jsonl")) as fh:
        alone = [p for p in map(json.loads, fh) if p["cond"] == "plain"]
    with open(os.path.join(R, "stage156", "data", "find-probes.jsonl")) as fh:
        given = [p for p in map(json.loads, fh) if p["cond"] == "given" and p["part"] == "test"]
    usual = decide144.sums_of(np.load(os.path.join(R, "stage156", "data", "ll", "five.find.npy"), mmap_mode="r"), given)
    mine = decide144.sums_of(np.load(os.path.join(HERE, "data", "ll", "five.edit.npy"), mmap_mode="r"), alone)
    written = lambda sums, rows: 100.0 * np.mean([bool((sums[(p["uuid"], p["cond"])] > D.HALF).all()) for p in rows])
    ids = {p["uuid"] for p in alone}
    kept = [p for p in given if p["uuid"] in ids]
    left = [p for p in given if p["uuid"] not in ids]
    print("the usual layout (stage 156, the page given): all %d questions %.1f %%; the %d that stage 159 edits %.1f %%; "
          "the %d it leaves out %.1f %%" % (len(given), written(usual, given), len(kept), written(usual, kept),
                                            len(left), written(usual, left)))
    print("alone on its page (stage 159, the page as it is): %.1f %%" % written(mine, alone))
    for nth in range(5):
        some = [p for p in kept if p["nth"] == nth]
        here = {p["uuid"] for p in some}
        print("    the question stood %d on its page (%3d): the usual layout %.1f %%, alone %.1f %%" % (
            nth + 1, len(some), written(usual, some), written(mine, [p for p in alone if p["uuid"] in here])))


if __name__ == "__main__":
    main()
