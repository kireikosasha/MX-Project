"""Stage 198: a school on the pages of the larger library.  The reader of stage 182 was taught on questions with the
three pages a search over the words found among the paragraphs of the training set of SQuAD; among the 748 thousand
pages of the larger library (stage 196) it takes the answer from a page that is not the page of the question for one
question of five where that page is found, and a third of its answers come from paragraphs of enwik9 it has never
seen in its school.  Here questions of the school get the pages the new search (stage 193: the words, the pieces of
the words, the pairs of words) finds first among all the pages of the larger library, the paragraphs of the training
set and of enwik9 alike; the two halves of the test keep the pages stage 196 found for them.

    python -I school198.py --train train-v1.1.json --dev dev-v1.1.json --taken taken.jsonl --enwik8 enwik8 \
        --enwik9 enwik9 --found found.jsonl --seek found.seek.jsonl --out DIR \
        [--school 3000] [--many 5] [--check 108] [--seed 0] [--bytes N]

--found is found.jsonl of stage 182 (the questions of the schools, their pages and answers), --seek found.seek.jsonl
of stage 196 (the pages of the new search for the questions of the two halves).  --school questions of the schools
are drawn by --seed; --many pages are kept for a question.  The cell is to read the pages of the questions of the two
halves (the paragraphs of the dev set of SQuAD, in their order, first, as in stages 182 and 196), the pages found for
the two halves, the pages found for the questions of the school.  Written: DIR/slib8-1, DIR/slib8-2, ... (enwik8
with its bytes 95..100 MB replaced by pages, as lib182.py writes them), DIR/slib-pages.jsonl (page, lib, source,
title, text, at, length), DIR/found.jsonl (uuid, part: taught, dev, test; home: the page of the question by its
number here, -1 when the cell does not read it; obj; found: the pages found first, by their numbers here; lib and
score: the ten pages found first by their numbers in the library and their sums) and DIR/school.json.

A check first, and the program stops when it fails: the first --check questions of the dev half are searched again
and have to get the ten pages stage 196 found for them.  --bytes N reads only the first N bytes of enwik9 (a trial:
the two halves are searched again in the smaller library and no check is made).  Nothing is taught here.
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for name in ("stage145", "stage156", "stage185", "stage193", "stage196"):
    sys.path.insert(0, os.path.join(HERE, "..", name))
from text145 import HEAD, MB, TAIL, TEST, escape  # noqa: E402
import search156  # noqa: E402
from search156 import unescape, words_of  # noqa: E402
from find185 import enwik_pages  # noqa: E402
from seek193 import KINDS  # noqa: E402
from wide196 import DEEP, SIZE, Terms, search  # noqa: E402

LAW = "seek"
T0 = time.time()


def log(s):
    print("%s (%.0f s)" % (s, time.time() - T0), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--taken", required=True)
    ap.add_argument("--enwik8", required=True)
    ap.add_argument("--enwik9", required=True)
    ap.add_argument("--found", required=True, help="found.jsonl of stage 182: the questions of the schools")
    ap.add_argument("--seek", required=True, help="found.seek.jsonl of stage 196: the pages of the two halves")
    ap.add_argument("--school", type=int, default=3000, help="how many questions of the schools are drawn")
    ap.add_argument("--many", type=int, default=5, help="the pages kept for a question")
    ap.add_argument("--check", type=int, default=108, help="questions of the dev half searched again")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bytes", type=int, default=0, help="a trial: only the first N bytes of enwik9")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    assert 1 <= args.many <= DEEP

    with open(args.taken) as fh:
        left = {json.loads(l)["sub"] for l in fh}
    valid = search156.library(args.dev, left, "dev")
    train = search156.library(args.train, left, "train")
    squad = valid + train
    question = {}
    for i, page in enumerate(squad):
        for uuid, q, a in page["asked"]:
            question[uuid] = (i, q, a)
    with open(args.found) as fh:
        taught = [r for r in map(json.loads, fh) if r["part"] == "taught"]
    with open(args.seek) as fh:
        halves = [r for r in map(json.loads, fh) if r["part"] in ("dev", "test")]
    for r in taught + halves:
        assert r["uuid"] in question and question[r["uuid"]][0] == r["home"] and question[r["uuid"]][2] == r["obj"], \
            "the questions"
    assert all(r["home"] >= len(valid) for r in taught) and all(r["home"] < len(valid) for r in halves)
    rng = np.random.default_rng(args.seed)
    school = [taught[i] for i in sorted(rng.choice(len(taught), min(args.school, len(taught)), replace=False))]
    again = halves if args.bytes else [r for r in halves if r["part"] == "dev"][:args.check]
    asked = school + again
    asks = [words_of(unescape(question[r["uuid"]][1])) for r in asked]

    # the pages: the paragraphs of SQuAD as stage 156 orders them, then those of enwik9 as stage 185 takes them
    terms = [Terms(name, kind, weight, asks) for name, kind, weight in KINDS]
    title, text = [], []
    for page in squad:
        ws = words_of(unescape(page["text"]) + " " + page["title"])
        for t in terms:
            t.add(len(text), ws)
        title.append(page["title"])
        text.append(page["text"])
    n = 0
    for name, page in enwik_pages(args.enwik9, args.bytes):
        ws = words_of(unescape(page) + " " + unescape(name))
        for t in terms:
            t.add(len(text), ws)
        title.append(name)
        text.append(page)
        n += 1
        if n % 200000 == 0:
            log("  %d paragraphs of enwik9" % n)
    log("the larger library: %d pages -- %d paragraphs of SQuAD and %d paragraphs of enwik9%s; %d questions of the "
        "schools of %d and %d questions of the two halves are searched; counts kept: %s" % (
            len(text), len(squad), n, " (its first %d bytes)" % args.bytes if args.bytes else "", len(school),
            len(taught), len(again), ", ".join("%d of %s" % (len(t.pw), t.name) for t in terms)))
    got, sums, _ = search(terms, len(text), asks, DEEP)
    del terms
    got, sums = got[LAW], sums[LAW]
    log("the larger library is searched")

    # the check against stage 196, and the pages of the two halves
    same = None
    if args.bytes:
        lib = {r["uuid"]: (f, s) for r, f, s in zip(again, got[len(school):], sums[len(school):])}
    else:
        same = sum(f == r["lib"] for r, f in zip(again, got[len(school):]))
        log("the check: the new search finds the %d pages of stage 196 in their order for %d of %d questions of the "
            "dev half" % (DEEP, same, len(again)))
        if same < 0.99 * len(again):
            log("the search of stage 196 is not repeated: stopped")
            sys.exit(1)
        lib = {r["uuid"]: (r["lib"], r["score"]) for r in halves}
    assert all(len(lib[r["uuid"]][0]) >= args.many for r in halves) and all(len(f) >= args.many for f in got)

    # the numbers of the search for the questions of the school
    keep = list(zip(got[:len(school)], school))
    rank = [f.index(r["home"]) if r["home"] in f else 99 for f, r in keep]
    inside = [[r["obj"] in text[i] for i in f[:args.many]] for f, r in keep]
    share = lambda v: 100.0 * float(np.mean(v))
    said = dict(questions=len(keep), top1=share([x < 1 for x in rank]), top3=share([x < 3 for x in rank]),
                top=share([x < args.many for x in rank]), inside3=share([any(x[:3]) for x in inside]),
                inside=share([any(x) for x in inside]),
                enwik1=share([f[0] >= len(squad) for f, _ in keep]),
                enwik=share([np.mean([i >= len(squad) for i in f[:args.many]]) for f, _ in keep]))
    log("the school: %d questions; the paragraph of the question is the first found for %.1f %%, among the first 3 "
        "for %.1f %%, %d for %.1f %%; the answer stands in one of the first 3 pages for %.1f %%, of %d for %.1f %%; "
        "a paragraph of enwik9 is the first page for %.1f %%, of the first %d pages %.1f %% are" % (
            len(keep), said["top1"], said["top3"], args.many, said["top"], said["inside3"], args.many,
            said["inside"], said["enwik1"], args.many, said["enwik"]))

    # the pages the cell reads: the pages of the questions of the halves first, then the pages found for the
    # halves, then the pages found for the school
    number = {i: i for i in range(len(valid))}
    order = list(range(len(valid)))
    for f in [lib[r["uuid"]][0] for r in halves] + got[:len(school)]:
        for i in f[:args.many]:
            if i not in number:
                number[i] = len(order)
                order.append(i)
    halves_read = len({i for r in halves for i in lib[r["uuid"]][0][:args.many]} | set(range(len(valid))))
    with open(args.enwik8, "rb") as fh:
        e8 = fh.read()
    assert len(e8) == 100 * MB
    os.makedirs(args.out, exist_ok=True)
    texts, pages, cur = [], [], bytearray()
    for new, i in enumerate(order):
        name = escape(title[i]) if i < len(squad) else title[i]  # enwik9 writes its titles as the file writes them
        head = (HEAD % (name, new + 1, new + 1)).encode()
        body = text[i].encode()
        if len(cur) + len(head) + len(body) + len(TAIL) > SIZE:
            texts.append(bytes(cur))
            cur = bytearray()
        pages.append(dict(page=new, lib=i, source=squad[i]["source"] if i < len(squad) else "enwik9", title=title[i],
                          text=len(texts) + 1, at=len(cur) + len(head), length=len(body)))
        cur += head + body + TAIL
    texts.append(bytes(cur))
    digests = []
    for k, t in enumerate(texts, 1):
        # what is left of the 5 MB is filled with one long run of a letter, as lib182.py fills it
        new = e8[:TEST[0]] + t + b"x" * (SIZE - len(t))
        assert len(new) == 100 * MB
        for r in pages:
            if r["text"] == k:
                assert new[TEST[0] + r["at"]:TEST[0] + r["at"] + r["length"]] == text[r["lib"]].encode()
        with open(os.path.join(args.out, "slib8-%d" % k), "wb") as fh:
            fh.write(new)
        digests.append(hashlib.sha256(new).hexdigest())
        log("slib8-%d: %d pages, they take %d bytes of %d; sha256 %s" % (
            k, sum(r["text"] == k for r in pages), len(t), SIZE, digests[-1]))
    with open(os.path.join(args.out, "slib-pages.jsonl"), "w") as fh:
        for r in pages:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(args.out, "found.jsonl"), "w") as fh:
        for r, f, s in zip(school, got, sums):
            fh.write(json.dumps(dict(uuid=r["uuid"], part="taught", home=number.get(r["home"], -1), obj=r["obj"],
                                     found=[number[i] for i in f[:args.many]], lib=f, score=s),
                                ensure_ascii=False) + "\n")
        for r in halves:
            f, s = lib[r["uuid"]]
            fh.write(json.dumps(dict(uuid=r["uuid"], part=r["part"], home=r["home"], obj=r["obj"],
                                     found=[number[i] for i in f[:args.many]], lib=f, score=s),
                                ensure_ascii=False) + "\n")
    numbers = dict(squad=len(squad), valid=len(valid), enwik9=n, pages=len(text), bytes=args.bytes, many=args.many,
                   seed=args.seed, taught=len(taught), school=said, checked=len(again), same=same, read=len(order),
                   read_halves=halves_read, texts=len(texts), sha256=digests,
                   read_enwik9=sum(i >= len(squad) for i in order),
                   read_train=sum(len(valid) <= i < len(squad) for i in order))
    with open(os.path.join(args.out, "school.json"), "w") as fh:
        json.dump(numbers, fh, indent=1)
    log("SCHOOL198 done: the cell is to read %d pages in %d texts (the %d pages of the questions of the two halves, "
        "%d more paragraphs of SQuAD, %d paragraphs of enwik9; %d of the pages are for the two halves) of the %d "
        "pages of the library" % (len(order), len(texts), len(valid), numbers["read_train"], numbers["read_enwik9"],
                                  halves_read, len(text)))


if __name__ == "__main__":
    main()
