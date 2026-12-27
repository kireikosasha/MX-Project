"""Stage 182: a library that is read once.  Every paragraph of SQuAD (the dev set and the training set, the articles
that stand in enwik8 left out, as in search156.py) is a page of the library: a page of a wiki with the title of its
article and the paragraph, and nothing else -- no question stands under it.  The pages are written one after another
into texts the cell can read: enwik8 with its bytes 95..100 MB replaced by pages (lib8-1, lib8-2, ...).  The cell
reads every text once, before any question.

Then the search of stage 156 (BM25 over words, no weights, the title counts) finds pages for every question:

    a question of a school   the first --teach pages among the pages of the training set
    a question of the test   the first --find pages among all the pages (as find8 of stage 156 found its one page)

lib-pages.jsonl says where every page stands (page: its number; text: the number of its text; at, length: its
paragraph among the 5 MB of pages), found.jsonl what was found for every question (home: the page of the question;
obj: the answer as it is written; found: the pages, the best first).

    python -I lib182.py --train train-v1.1.json --dev dev-v1.1.json --taken taken.jsonl --enwik8 enwik8 \\
                        --questions apart-probes.jsonl --out DIR [--teach 3] [--find 10] [--few N]
"""
import argparse
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage156"))
sys.path.insert(0, os.path.join(HERE, "..", "stage145"))
import search156  # noqa: E402
from text145 import HEAD, MB, TAIL, TEST, escape  # noqa: E402

SIZE = TEST[1] - TEST[0]
T0 = time.time()


def log(s):
    print("%s (%.0f s)" % (s, time.time() - T0), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--taken", required=True)
    ap.add_argument("--enwik8", required=True)
    ap.add_argument("--questions", required=True, help="apart-probes.jsonl of stage 181: the questions and their parts")
    ap.add_argument("--out", required=True)
    ap.add_argument("--teach", type=int, default=3, help="the pages found for a question of a school")
    ap.add_argument("--find", type=int, default=10, help="the pages found for a question of the test")
    ap.add_argument("--few", type=int, default=1, help="a trial: only every so-manieth question")
    args = ap.parse_args()
    with open(args.taken) as fh:
        left = {json.loads(l)["sub"] for l in fh}
    valid = search156.library(args.dev, left, "dev")
    taught = search156.library(args.train, left, "train")
    pages = valid + taught
    with open(args.enwik8, "rb") as fh:
        e8 = fh.read()
    assert len(e8) == 100 * MB
    os.makedirs(args.out, exist_ok=True)

    # the texts of the library
    texts, rows, cur = [], [], bytearray()
    for i, p in enumerate(pages):
        head = (HEAD % (escape(p["title"]), i + 1, i + 1)).encode()
        body = p["text"].encode()
        if len(cur) + len(head) + len(body) + len(TAIL) > SIZE:
            texts.append(bytes(cur))
            cur = bytearray()
        rows.append(dict(page=i, source=p["source"], title=p["title"], text=len(texts) + 1, at=len(cur) + len(head),
                         length=len(body)))
        cur += head + body + TAIL
    texts.append(bytes(cur))
    for k, t in enumerate(texts, 1):
        # what is left of the 5 MB is filled with one long run of a letter: it is no word and gives no points
        new = e8[:TEST[0]] + t + b"x" * (SIZE - len(t))
        assert len(new) == 100 * MB
        for r in rows:
            if r["text"] == k:
                assert new[TEST[0] + r["at"]:TEST[0] + r["at"] + r["length"]] == pages[r["page"]]["text"].encode()
        with open(os.path.join(args.out, "lib8-%d" % k), "wb") as fh:
            fh.write(new)
        log("lib8-%d: %d pages, they take %d bytes of %d; sha256 %s" % (
            k, sum(r["text"] == k for r in rows), len(t), SIZE, hashlib.sha256(new).hexdigest()))
    with open(os.path.join(args.out, "lib-pages.jsonl"), "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    log("the library: %d pages (%d of %d articles of the dev set, %d of %d articles of the training set), %d bytes of "
        "paragraphs, %d bytes with the heads of the pages, %d texts" % (
            len(pages), len(valid), len({p["title"] for p in valid}), len(taught), len({p["title"] for p in taught}),
            sum(r["length"] for r in rows), sum(len(t) for t in texts), len(texts)))

    # what the search finds for every question
    home, question, answer = {}, {}, {}
    for i, p in enumerate(pages):
        for uuid, q, a in p["asked"]:
            home[uuid], question[uuid], answer[uuid] = i, q, a
    with open(args.questions) as fh:
        probes = [json.loads(l) for l in fh][::args.few]
    assert all(p["uuid"] in home for p in probes), "a question that stands on no page of the library"
    every, school = search156.Index(pages, True), search156.Index(taught, True)
    log("the search is ready: %d questions" % len(probes))
    ranks = {}
    with open(os.path.join(args.out, "found.jsonl"), "w") as fh:
        for p in probes:
            u = p["uuid"]
            if p["part"] == "taught":
                assert pages[home[u]]["source"] == "train", "a question of a school on a page of the dev set"
                found = [int(i) + len(valid) for i in school.find(question[u], args.teach)]
            else:
                assert pages[home[u]]["source"] == "dev", "a question of the test on a page of the training set"
                found = [int(i) for i in every.find(question[u], args.find)]
            ranks.setdefault(p["part"], []).append(found.index(home[u]) if home[u] in found else 99)
            fh.write(json.dumps(dict(uuid=u, part=p["part"], home=home[u], obj=answer[u], found=found),
                                ensure_ascii=False) + "\n")
    for part, r in sorted(ranks.items()):
        share = lambda k: 100.0 * sum(x < k for x in r) / len(r)
        if part == "taught":
            log("the questions of the schools: %d; among the %d pages of the training set the page of the question "
                "is the first found at %.1f %%, among the first %d at %.1f %%" % (
                    len(r), len(taught), share(1), args.teach, share(args.teach)))
        else:
            log("the %s half: %d questions; among all the %d pages the page of the question is the first found at "
                "%.1f %%, among the first 3 at %.1f %%, 5 at %.1f %%, %d at %.1f %%" % (
                    part, len(r), len(pages), share(1), share(3), share(5), args.find, share(args.find)))


if __name__ == "__main__":
    main()
