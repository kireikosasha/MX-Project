"""Stage 195, the notebook of the library read once: the pages of every question by the law of stage 193 (BM25 over
the words, the pieces of four signs of the words x 0.5, the pairs of words x 0.25; seek193.py).

found.jsonl of lib182.py holds what the search over the words alone found: for a question of a school the first
pages among the pages of the training set, for a question of the test the first ten among all the pages.  Here the
same lines are written with the pages the new law finds, in the same two libraries and as many of them.

    python -I found195.py --train train-v1.1.json --dev dev-v1.1.json --taken taken.jsonl --pages lib-pages.jsonl \
        --found found.jsonl --out found-seek.jsonl --numbers found.json [--say dev] [--few N]

Two checks first: the pages are the pages of the library of lib182.py, in its order, and the search over the words
alone, made again, finds the pages of found.jsonl.  --say names the halves of the test whose numbers are counted and
said (a trial says the dev half only; the lines of both halves are written).  --few N: a trial, only every N-th
question of the schools is found again (the other lines of the schools are left out).
"""
import argparse
import hashlib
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

T0 = time.time()


def log(s):
    print("%s (%.0f s)" % (s, time.time() - T0), flush=True)


def digest(rows):
    """One number for the lines of the questions of the two halves of the test, in their order."""
    h = hashlib.sha256()
    for r in rows:
        if r["part"] in ("dev", "test"):
            h.update(json.dumps([r["uuid"], r["part"], r["home"], r["found"]]).encode())
    return h.hexdigest()


def find(docs, asks, many, shift):
    """For every question: the first pages by the words alone and by the three sums (the numbers of the pages are
    shifted by shift)."""
    index = {name: Index(docs, asks, kind) for name, kind, _ in KINDS}
    old, new = [], []
    for a in asks:
        s = index["words"].scores(a)
        old.append([int(i) + shift for i in top(s, many)])
        for name, _, weight in KINDS[1:]:
            s = s + weight * index[name].scores(a)
        new.append([int(i) + shift for i in top(s, many)])
    return old, new


def shares(found, rows, tops):
    ranks = np.array([f.index(r["home"]) if r["home"] in f else 99 for f, r in zip(found, rows)])
    return dict(questions=len(ranks), **{"top%d" % k: 100.0 * float((ranks < k).mean()) for k in tops})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--taken", required=True)
    ap.add_argument("--pages", required=True, help="lib-pages.jsonl of lib182.py")
    ap.add_argument("--found", required=True, help="found.jsonl of lib182.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--numbers", required=True)
    ap.add_argument("--say", nargs="+", default=["dev", "test"], choices=("dev", "test"))
    ap.add_argument("--few", type=int, default=1)
    args = ap.parse_args()

    with open(args.taken) as fh:
        left = {json.loads(l)["sub"] for l in fh}
    valid = search156.library(args.dev, left, "dev")
    pages = valid + search156.library(args.train, left, "train")
    with open(args.pages) as fh:
        lib = [json.loads(l) for l in fh]
    assert len(lib) == len(pages), "the library has %d pages, here are %d" % (len(lib), len(pages))
    for i, (r, p) in enumerate(zip(lib, pages)):
        assert r["page"] == i and r["title"] == p["title"] and r["length"] == len(p["text"].encode()), i
    question = {}
    for i, page in enumerate(pages):
        for uuid, q, _ in page["asked"]:
            question[uuid] = (i, q)
    with open(args.found) as fh:
        rows = [json.loads(l) for l in fh]
    asked = [r for r in rows if r["part"] in ("dev", "test")]
    school = [r for r in rows if r["part"] == "taught"][::args.few]
    assert asked and school and len(asked) + sum(r["part"] == "taught" for r in rows) == len(rows)
    assert all(question[r["uuid"]][0] == r["home"] for r in asked + school)
    assert all(r["home"] < len(valid) for r in asked) and all(r["home"] >= len(valid) for r in school)
    find_many, teach_many = len(asked[0]["found"]), len(school[0]["found"])
    assert all(len(r["found"]) == find_many for r in asked) and all(len(r["found"]) == teach_many for r in school)
    log("the library: %d pages, the pages of lib182.py in its order; %d questions of the two halves (%d pages "
        "each), %d questions of the schools (%d pages each among the %d pages of the training set)" % (
            len(pages), len(asked), find_many, len(school), teach_many, len(pages) - len(valid)))

    docs = [words_of(unescape(page["text"]) + " " + page["title"]) for page in pages]
    numbers = dict(pages=len(pages), questions=len(asked), school=len(school), piece=PIECE, pieces=PIECES,
                   pairs=PAIRS, laws=dict(words={}, seek={}))
    seek = {}
    for name, group, lib_docs, many, shift in (("the two halves", asked, docs, find_many, 0),
                                               ("the schools", school, docs[len(valid):], teach_many, len(valid))):
        asks = [words_of(unescape(question[r["uuid"]][1])) for r in group]
        old, new = find(lib_docs, asks, many, shift)
        first = sum(o[0] == r["found"][0] for o, r in zip(old, group))
        whole = sum(o == r["found"] for o, r in zip(old, group))
        log("the check, %s: the search over the words alone finds the first page of found.jsonl for %d of %d "
            "questions, all its %d pages in their order for %d" % (name, first, len(group), many, whole))
        if first < 0.99 * len(group):
            log("the search of lib182.py is not repeated: stopped")
            sys.exit(1)
        if group is asked:
            numbers.update(first=first, whole=whole)
            for law, found in (("words", old), ("seek", new)):
                for part in args.say:
                    pick = [i for i, r in enumerate(group) if r["part"] == part]
                    said = shares([found[i] for i in pick], [group[i] for i in pick], (1, 3, 5, 10))
                    numbers["laws"][law][part] = said
                    log("%s, the %s half (%d questions): the page of the question is the first found for %.1f %%, "
                        "among the first 3 for %.1f %%, 5 for %.1f %%, 10 for %.1f %%" % (
                            law, part, said["questions"], said["top1"], said["top3"], said["top5"], said["top10"]))
        else:
            numbers.update(school_first=first, school_whole=whole)
            for law, found in (("words", old), ("seek", new)):
                said = shares(found, group, (1, teach_many))
                numbers["laws"][law]["taught"] = dict(questions=said["questions"], top1=said["top1"],
                                                      top=said["top%d" % teach_many], many=teach_many)
                log("%s, the questions of the schools (%d): the page of the question is the first found for "
                    "%.1f %%, among the first %d for %.1f %%" % (
                        law, said["questions"], said["top1"], teach_many, said["top%d" % teach_many]))
        seek.update({r["uuid"]: f for r, f in zip(group, new)})

    out = [dict(r, found=seek[r["uuid"]]) for r in rows if r["uuid"] in seek]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out + ".new", "w") as fh:
        for r in out:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(args.out + ".new", args.out)
    numbers.update(said=list(args.say), few=args.few, halves=digest(out))
    with open(args.numbers, "w") as fh:
        json.dump(numbers, fh, indent=1)
    log("FOUND195 done: %s, %d lines; the pages of the two halves: %s" % (
        os.path.basename(args.out), len(out), numbers["halves"]))


if __name__ == "__main__":
    main()
