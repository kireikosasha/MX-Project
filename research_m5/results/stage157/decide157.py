"""Stage 157: the answers by the rule of README.  GPT-2 small that was taught the questions of the school with their
answers and no paragraphs (tune157.py) answers the questions of the valid megabyte from its weights.  Next to it, on
the same answers: GPT-2 small of stage 149 that reads the page it is given, and the numbers of the device of stage
156 (the page given and the page found by the search among all the paragraphs of SQuAD), as its decisions say.

    python decide157.py            # the test half and the rule
    python decide157.py --part dev # the same table for the dev half (no rule)
"""
import argparse
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
HALF = math.log(0.5)
# stage 156, the library of 900 MB: written and the bits of an answer
DEVICE = {"dev": {"given": (33.3, 3.88), "found": (25.3, 13.96)},
          "test": {"given": (30.8, 4.26), "found": (24.3, 13.66)}}


def numbers(rows):
    n = len(rows)
    return (100.0 * sum(r["least"] > HALF for r in rows) / n, -sum(r["sum"] for r in rows) / n / math.log(2),
            100.0 * sum(r["sum"] > HALF for r in rows) / n, 100.0 * sum(r["greedy"] for r in rows) / n)


def show(label, rows):
    return "%-44s written %5.1f %%; the answer costs %5.2f bits, the whole answer more than a half %5.1f %%, every " \
           "token the likeliest %5.1f %% (%d)" % ((label,) + numbers(rows) + (len(rows),))


def load(path, part):
    with open(path) as fh:
        return [r for r in map(json.loads, fh) if r["part"] == part]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="test", choices=("test", "dev"))
    ap.add_argument("--data", default=os.path.join(HERE, "data"))
    args = ap.parse_args()
    closed = load(os.path.join(args.data, "gpt157-gpt2.jsonl"), args.part)
    print("real questions, the %s half: %d answers, %d of them the first question of a page" % (
        args.part, len(closed), sum(r["nth"] == 0 for r in closed)))
    print(show("GPT-2 small, no page", closed))
    print(show("  the first question of a page", [r for r in closed if r["nth"] == 0]))
    print(show("  the later questions of a page", [r for r in closed if r["nth"] > 0]))
    path = os.path.join(HERE, "..", "stage149", "data", "gpt149-gpt2.jsonl")
    if os.path.exists(path):
        given = load(path, args.part)
        assert [r["uuid"] for r in given] == [r["uuid"] for r in closed]
        print(show("GPT-2 small, the page given (stage 149)", given))
    mine = DEVICE[args.part]
    print("the device of stage 156 (2,588,989 weights): the page given: written %.1f %%, the answer costs %.2f bits; "
          "the page found by the search: written %.1f %%, %.2f bits" % (mine["given"] + mine["found"]))
    if args.part != "test":
        return
    got, found = numbers(closed)[0], mine["found"][0]
    share = got / found
    word = ("the weights do not stand in for the page" if share < 1 / 3 else
            "the weights stand in for the page" if share >= 2 / 3 else "the weights stand in for a half of the page")
    print("The rule of README (the test half of the real questions)")
    print("  A: GPT-2 small with no page writes %.1f %% of the answers, the device with the page it found %.1f %% "
          "(%.2f of it): %s" % (got, found, share, word))


if __name__ == "__main__":
    main()
