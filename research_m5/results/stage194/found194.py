"""Stage 194: the reader of three pages with the new search.  Stage 182 read the library once: the cell has read
every paragraph of SQuAD before any question, and the reader over a question and pages takes the pages a search
found (found.jsonl of lib182.py: BM25 over the words, stage 156).  Here the ten pages of every question of the two
halves of the test are found again by the law of stage 193 (the words, the pieces of four signs of the words x 0.5,
the pairs of words x 0.25; seek193.py) -- nothing else changes, no page is read again.

    python -I found194.py --train train-v1.1.json --dev dev-v1.1.json --taken taken.jsonl --pages lib-pages.jsonl \
        --found found.jsonl --out found-seek.jsonl --numbers found.json [--say dev]

writes found-seek.jsonl (found.jsonl with the pages of the questions of the dev and the test half found by the new
law; the lines of the questions of the schools stay as they are) and the numbers of the search.  --say names the
halves whose numbers are counted and said (a trial says the dev half only).  Two checks first: the pages are the
pages of the library of stage 182, in its order, and the search over the words alone finds the pages of found.jsonl.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage145"))
sys.path.insert(0, os.path.join(HERE, "..", "stage156"))
sys.path.insert(0, os.path.join(HERE, "..", "stage193"))
import search156  # noqa: E402
from search156 import unescape, words_of  # noqa: E402
from seek193 import KINDS, PAIRS, PIECE, PIECES, Index, top  # noqa: E402

FIND = 10
T0 = time.time()


def log(s):
    print("%s (%.0f s)" % (s, time.time() - T0), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--taken", required=True)
    ap.add_argument("--pages", required=True, help="lib-pages.jsonl of stage 182")
    ap.add_argument("--found", required=True, help="found.jsonl of stage 182")
    ap.add_argument("--out", required=True)
    ap.add_argument("--numbers", required=True)
    ap.add_argument("--say", nargs="+", default=["dev", "test"], choices=("dev", "test"))
    args = ap.parse_args()

    with open(args.taken) as fh:
        left = {json.loads(l)["sub"] for l in fh}
    valid = search156.library(args.dev, left, "dev")
    pages = valid + search156.library(args.train, left, "train")
    with open(args.pages) as fh:
        lib = [json.loads(l) for l in fh]
    assert len(lib) == len(pages), "the library of stage 182 has %d pages, here are %d" % (len(lib), len(pages))
    for i, (r, p) in enumerate(zip(lib, pages)):
        assert r["page"] == i and r["title"] == p["title"] and r["length"] == len(p["text"].encode()), i
    question = {}
    for i, page in enumerate(valid):
        for uuid, q, _ in page["asked"]:
            question[uuid] = (i, q)
    with open(args.found) as fh:
        rows = [json.loads(l) for l in fh]
    asked = [r for r in rows if r["part"] in ("dev", "test")]
    assert asked and all(len(r["found"]) == FIND and question[r["uuid"]][0] == r["home"] for r in asked)
    log("the library: %d pages, the pages of stage 182 in its order; %d questions of the two halves (and %d lines of "
        "the questions of the schools, left as they are)" % (len(pages), len(asked), len(rows) - len(asked)))

    docs = [words_of(unescape(page["text"]) + " " + page["title"]) for page in pages]
    asks = [words_of(unescape(question[r["uuid"]][1])) for r in asked]
    index = {name: Index(docs, asks, kind) for name, kind, _ in KINDS}
    old, new = [], []
    for a in asks:
        s = index["words"].scores(a)
        old.append([int(i) for i in top(s, FIND)])
        for name, _, weight in KINDS[1:]:
            s = s + weight * index[name].scores(a)
        new.append([int(i) for i in top(s, FIND)])
    first = sum(o[0] == r["found"][0] for o, r in zip(old, asked))
    whole = sum(o == r["found"] for o, r in zip(old, asked))
    log("the check: the search over the words alone finds the first page of found.jsonl for %d of %d questions, all "
        "its ten pages in their order for %d" % (first, len(asked), whole))
    if first < 0.99 * len(asked):
        log("the search of stage 182 is not repeated: stopped")
        sys.exit(1)

    numbers = dict(pages=len(pages), questions=len(asked), first=first, whole=whole, piece=PIECE, pieces=PIECES,
                   pairs=PAIRS, laws={})
    for law, found in (("words", old), ("seek", new)):
        said = {}
        for part in args.say:
            ranks = np.array([f.index(r["home"]) if r["home"] in f else 99
                              for f, r in zip(found, asked) if r["part"] == part])
            said[part] = dict(questions=len(ranks), **{"top%d" % k: 100.0 * float((ranks < k).mean())
                                                       for k in (1, 3, 5, 10)})
            log("%s, the %s half (%d questions): the page of the question is the first found for %.1f %%, among the "
                "first 3 for %.1f %%, 5 for %.1f %%, 10 for %.1f %%" % (
                    law, part, len(ranks), said[part]["top1"], said[part]["top3"], said[part]["top5"],
                    said[part]["top10"]))
        numbers["laws"][law] = said

    seek = {r["uuid"]: f for r, f in zip(asked, new)}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out + ".new", "w") as fh:
        for r in rows:
            if r["uuid"] in seek and r["part"] in ("dev", "test"):
                r = dict(r, found=seek[r["uuid"]])
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(args.out + ".new", args.out)
    numbers["said"] = list(args.say)
    with open(args.numbers, "w") as fh:
        json.dump(numbers, fh, indent=1)
    log("FOUND194 done: %s" % os.path.basename(args.out))


if __name__ == "__main__":
    main()
