"""Stage 190: the decision.  run190.sh leaves in the folder of logs what same190.py found (the states and the answers
of the short reading against the long one), the seconds of the readings and the answers on the made-up pages in
two orders.  The rules C and T are those of README.

    python decide190.py --logs logs [--gold ../stage175/data/gold.json]
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage175"))
from span175 import scores_of  # noqa: E402

SAME, OTHER = 99.0, 95.0  # C: the share of the questions of the head with the same answer, %
FIVE, TWO = 5.0, 2.0  # T: how many times the long reading of the pages is longer than the short one


def best_of(asked, answers):
    """(title, question) -> the answer of the piece the device is the surest of, and the answers to compare with."""
    said = {}
    with open(answers) as fh:
        for row in map(json.loads, fh):
            said.setdefault(row["uuid"].rsplit(".", 1)[0], []).append((row["logp"], row["answer"]))
    with open(asked, encoding="utf-8") as fh:
        return {(q["title"], q["question"]): (max(said[q["uuid"]])[1], q["answers"]) for q in json.load(fh)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", required=True)
    ap.add_argument("--gold", default=os.path.join(HERE, "..", "stage175", "data", "gold.json"))
    ap.add_argument("--before", default=os.path.join(HERE, "..", "stage177", "data", "answers", "blind.alone.jsonl"))
    ap.add_argument("--head", default=os.path.join(HERE, "data", "answers", "blind.head.jsonl"))
    args = ap.parse_args()
    get = lambda name: json.load(open(os.path.join(args.logs, name)))
    states, pages, head, sec = get("states-pages.json"), get("answers-pages.json"), get("answers-head.json"), get(
        "seconds.json")
    print("STAGE 190: the short reading against the long one")
    print("  the made-up pages, the library of 90 MB: the same answer at %d of %d copies of a page; %d states of the "
          "cell at the same places, %.4f %% of their numbers the same as kept, the greatest difference %.6f" % (
              pages["same"], pages["questions"], states["states"],
              100.0 * states["equal"] / max(states["numbers"], 1), states["greatest"]))
    share = 100.0 * head["same"] / head["questions"]
    line = "  the head of alone8, the library of 900 MB: the same answer at %d of %d questions (%.1f %%)" % (
        head["same"], head["questions"], share)
    if os.path.exists(args.gold) and os.path.exists(args.head):
        gold = json.load(open(args.gold))
        short = {r["uuid"]: r["answer"] for r in map(json.loads, open(args.head))}
        long = {r["uuid"]: r["answer"] for r in map(json.loads, open(args.before)) if r["uuid"] in short}
        em = lambda said: 100.0 * sum(scores_of(a, gold[u])[0] for u, a in said.items()) / len(said)
        line += "; the exact match on them %.1f %% long, %.1f %% short" % (em(long), em(short))
    print(line)
    print("  seconds on four cores: the long reading of the pages %d; the short one %d the first time, %d when what "
          "is counted once is there; the head with the library of 900 MB: the tables %d, the memory and the cell %d, "
          "the reader %d" % (sec["long"], sec["first"], sec["warm"], sec["tables"], sec["cell"], sec["read"]))
    names = [os.path.join(args.logs, n) for n in (
        "asked-first.json", "answers-first.jsonl", "asked-other.json", "answers-other.jsonl")]
    if all(os.path.exists(n) for n in names):
        a, b = best_of(names[0], names[1]), best_of(names[2], names[3])
        assert set(a) == set(b)
        right = lambda d: sum(int(scores_of(v[0], v[1])[0]) for v in d.values() if v[1])
        print("  the pages in the other order (for reading): the same answer at %d of %d questions; the answer is "
              "the one written beforehand at %d (the order of the file) and at %d (the other order)" % (
                  sum(a[k][0] == b[k][0] for k in a), len(a), right(a), right(b)))
    if share >= SAME:
        verdict = "the short reading is the same reading"
    elif share < OTHER:
        verdict = "the short reading is another reading"
    else:
        verdict = "the short reading is nearly the same reading"
    print("  C: %s (the same answer at %.1f %% of the questions of the head; %.0f %% and more: the same, under "
          "%.0f %%: another)" % (verdict, share, SAME, OTHER))
    times = sec["long"] / max(sec["warm"], 1)
    if times >= FIVE:
        verdict = "a batch of pages is five times cheaper and more"
    elif times < TWO:
        verdict = "a batch of pages is hardly cheaper"
    else:
        verdict = "a batch of pages is several times cheaper"
    print("  T: %s (the long reading takes %.1f times the short one: %d s against %d s; %.0f and more: five times, "
          "under %.0f: hardly)" % (verdict, times, sec["long"], sec["warm"], FIVE, TWO))


if __name__ == "__main__":
    main()
