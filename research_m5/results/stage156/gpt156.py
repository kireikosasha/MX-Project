"""Stage 156, a look after the result (not a rule, an estimate and not a reading): what GPT-2 small after the school
(stage 149, the page given) wrote on the questions whose paragraph the search finds.  If it read a found page as it
reads the given one where the paragraph is the question's own, and wrote nothing where it is not, the share below
times the share of the questions found is what it would write with the search.  The device's own numbers are next
to it, on the same questions.

    python gpt156.py --part dev
"""
import argparse
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
HALF = math.log(0.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="dev", choices=("test", "dev"))
    args = ap.parse_args()
    with open(os.path.join(HERE, "..", "stage149", "data", "gpt149-gpt2.jsonl")) as fh:
        gpt = {r["uuid"]: r for r in map(json.loads, fh) if r["part"] == args.part}
    with open(os.path.join(HERE, "data", "find-probes.jsonl")) as fh:
        rows = [p for p in map(json.loads, fh) if p["part"] == args.part]
    for way in ("all", "valid"):
        probes = [p for p in rows if p["cond"] == way]
        assert len(probes) == len(gpt) and all(p["uuid"] in gpt for p in probes)
        found = [p for p in probes if p["found"]]
        every = lambda some: 100.0 * sum(gpt[p["uuid"]]["least"] > HALF for p in some) / len(some)
        bits = lambda some: -sum(gpt[p["uuid"]]["sum"] for p in some) / len(some) / math.log(2)
        print("%s, the %s half: GPT-2 small after the school, the page given: every token more than a half at %.1f %% "
              "of the %d answers (%.2f bits); on the %d whose paragraph the search finds at %.1f %% (%.2f bits), on "
              "the other %d at %.1f %%; the estimate with the search: %.1f %% (%.2f of the page given)" % (
                  way, args.part, every(probes), len(probes), bits(probes), len(found), every(found), bits(found),
                  len(probes) - len(found), every([p for p in probes if not p["found"]]),
                  every(found) * len(found) / len(probes), every(found) * len(found) / len(probes) / every(probes)))


if __name__ == "__main__":
    main()
