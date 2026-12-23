"""Stage 139, a reading after the run: where in the page the answer stands.  For the facts of a split whose page holds
the answer: is the answer in the first sentence of the page, in the first two, in the sentence that shares the most
words with the question (the words of the subject and the commonest words aside; ties: the earliest).  A rule
without weights that would find the sentence could hand a reader of sentences its sentence; this measures how often.

    python where139.py [--split test]
"""
import argparse
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
REGION = {"valid": 90_000_000, "test": 95_000_000}
WORD = re.compile(r"[A-Za-z0-9\x80-\uffff]+")
COMMON = {"is", "a", "the", "of", "in", "was", "to", "and", "by", "an", "has", "used", "that"}


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    with open(os.path.join(HERE, "data", "probes.jsonl")) as fh:
        probes = [p for p in map(json.loads, fh) if p["split"] == args.split and p["form"] == "plain"
                  and p["cond"] == "page" and p["in_passage"]]
    n = first = two = best = some = 0
    counts = []
    with open(os.path.join(HERE, "data", "facts8"), "rb") as fh:
        for p in probes:
            back = min(8000, p["at"])
            fh.seek(REGION[args.split] + p["at"] - back)
            b = fh.read(back + p["length"])
            body = b[b.rfind(b'xml:space="preserve">') + 21:].decode("utf-8", "replace")
            cut = body.rfind("\n\n")
            page, question = body[:cut], body[cut + 2:]
            answer = esc(p["obj"])
            assert question.endswith(answer), (question, answer)
            sentences = [s for s in re.split(r"(?<=[.!?])\s+|\n+", page) if s.strip()]
            asked = {w.lower() for w in WORD.findall(question[:-len(answer)])}
            asked -= {w.lower() for w in WORD.findall(esc(p["sub"]))} | COMMON
            has = [answer in s for s in sentences]
            shared = [len(asked & {w.lower() for w in WORD.findall(s)}) for s in sentences]
            k = max(range(len(sentences)), key=lambda i: (shared[i], -i))
            n += 1
            some += any(has)
            first += has[0]
            two += any(has[:2])
            best += has[k]
            counts.append(len(sentences))
    print("%s: %d pages that hold the answer, %d sentences in the middle page" % (args.split, n, sorted(counts)[n // 2]))
    print("  the answer stands in some sentence of the page at %.1f %%, in the first sentence at %.1f %%, in the first "
          "two at %.1f %%, in the sentence that shares the most words with the question at %.1f %%" % (
              100 * some / n, 100 * first / n, 100 * two / n, 100 * best / n))


if __name__ == "__main__":
    main()
