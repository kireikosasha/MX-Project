"""A look after stage 161 (not a rule): where in its paragraph the answer of a question stands, by the place of the
question on its page in the school.  If the people who wrote the questions went through the paragraph from its start
to its end, the number of lines above a question tells where to look for its answer.

    python -I place161.py --train train-v1.1.json --dev dev-v1.1.json --probes school-probes.jsonl
"""
import argparse
import json

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--probes", required=True, help="school-probes.jsonl of the school of stage 145")
    args = ap.parse_args()
    where = {}
    for path in (args.train, args.dev):
        with open(path, encoding="utf-8") as fh:
            for article in json.load(fh)["data"]:
                for p in article["paragraphs"]:
                    for q in p["qas"]:
                        where[q["id"]] = q["answers"][0]["answer_start"] / max(len(p["context"]), 1)
    with open(args.probes) as fh:
        probes = [p for p in map(json.loads, fh)]
    for label, pick in (("the taught part of the school text 1 (the questions the device learned on)",
                         lambda p: p["split"] == "test"),
                        ("the valid megabyte, the dev half", lambda p: p["split"] == "valid" and p["part"] == "dev"),
                        ("the valid megabyte, the test half", lambda p: p["split"] == "valid" and p["part"] == "test")):
        some = [p for p in probes if pick(p) and p["uuid"] in where]
        print("%s: %d questions" % (label, len(some)))
        for nth in range(5):
            x = np.array([where[p["uuid"]] for p in some if p["nth"] == nth])
            print("    the question stands %d on its page (%5d): the answer begins at %.2f of the paragraph on average, "
                  "the middle %.2f; in its first third at %4.1f %%, in its last third at %4.1f %%" % (
                      nth + 1, len(x), x.mean(), np.median(x), 100 * (x < 1 / 3).mean(), 100 * (x >= 2 / 3).mean()))
        nth = np.array([p["nth"] for p in some], dtype=float)
        x = np.array([where[p["uuid"]] for p in some])
        print("    the place of the question and the place of the answer: correlation %.2f" % np.corrcoef(nth, x)[0, 1])


if __name__ == "__main__":
    main()
