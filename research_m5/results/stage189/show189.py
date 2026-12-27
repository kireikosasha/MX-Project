"""Stage 189: the answers of the device on pages of one's own, as text.  A question whose page was read in pieces
gets the answer of the piece where the device was the surest; the other pieces are listed after it.  Where the file
of pages names answers to compare with, the answer is scored by the rules of SQuAD.

    python show189.py --asked DIR/own-asked.json --answers DIR/answers.jsonl
"""
import argparse
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage175"))
from span175 import scores_of  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asked", required=True)
    ap.add_argument("--answers", required=True)
    args = ap.parse_args()
    with open(args.asked, encoding="utf-8") as fh:
        asked = json.load(fh)
    said = {}
    with open(args.answers) as fh:
        for row in map(json.loads, fh):
            uuid, piece = row["uuid"].rsplit(".", 1)
            said.setdefault(uuid, []).append((row["logp"], int(piece), row["answer"]))
    title, scored = None, []
    for q in asked:
        got = sorted(said[q["uuid"]], reverse=True)
        assert len(got) == q["pieces"], "%s: %d pieces are answered of %d" % (q["uuid"], len(got), q["pieces"])
        if q["title"] != title:
            title = q["title"]
            print()
            print("== %s" % title)
        lp, piece, answer = got[0]
        print("   Q: %s" % q["question"])
        print("   A: %s   (the share the device gives this run of words: %.2f%s)" % (
            answer, math.exp(lp), "" if q["pieces"] == 1 else "; piece %d of %d" % (piece, q["pieces"])))
        for lp2, piece2, answer2 in got[1:]:
            print("        piece %d: %s (%.2f)" % (piece2, answer2, math.exp(lp2)))
        if q["answers"]:
            em, f1 = scores_of(answer, q["answers"])
            scored.append((em, f1))
            print("      to compare with: %s -- %s" % (" | ".join(q["answers"]), "the same" if em else (
                "not the same (F1 %.2f)" % f1)))
    print()
    print("OWN189: %d questions on %d pages answered" % (len(asked), len({q["page"] for q in asked})))
    if scored:
        print("OWN189: of the %d questions with an answer to compare with, the answer of the device is the same at "
              "%d (the exact match %.1f %%, F1 %.1f %%)" % (
                  len(scored), int(sum(s[0] for s in scored)), 100.0 * sum(s[0] for s in scored) / len(scored),
                  100.0 * sum(s[1] for s in scored) / len(scored)))


if __name__ == "__main__":
    main()
