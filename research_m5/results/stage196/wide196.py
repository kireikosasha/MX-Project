"""Stage 196: the larger library, read when it is asked.  The device of stage 182 keeps the states of the cell on
every page of its library: 4.8 GB for the 20 thousand paragraphs of SQuAD.  A library of 748 thousand pages (the
paragraphs of enwik9 beside those of SQuAD, the library "wide" of stage 185) kept that way would take 140 GB.  Here
the cell reads only the pages the search finds for the questions that are asked: for every question of the two
halves the pages found first among all the pages of the larger library (--many of them, ten when it is not said),
by each of two searches with no weights --

    words   BM25 over the words of a page and of its title (stage 156; the search of stages 182 and 185)
    seek    BM25 over the words x 1, over the pieces of four signs of every word x 0.5, over the pairs of words that
            stand side by side x 0.25 (the law of stage 193, its three numbers as they were chosen there)

-- and the pages of the questions themselves (the paragraphs of the dev set of SQuAD, in their order, first: the
reader is asked from the page of the question alone too, as in stage 182).

    python -I wide196.py --train train-v1.1.json --dev dev-v1.1.json --taken taken.jsonl --enwik8 enwik8 \
        --enwik9 enwik9 --found found.jsonl --base-seek found-seek.jsonl --wide found.wide.jsonl --out DIR \
        [--many 10] [--say dev] [--bytes N]

writes DIR/wlib8-1, DIR/wlib8-2, ... (enwik8 with its bytes 95..100 MB replaced by pages, as lib182.py writes them),
DIR/wlib-pages.jsonl (page: its number here; lib: its number in the larger library; source: dev, train, enwik9;
title; text; at; length), DIR/found.words.jsonl and DIR/found.seek.jsonl (uuid, part, home, obj, found: the pages
found first, by their numbers here -- what pair182.py reads; lib and score: the ten pages found first by their
numbers in the library and their sums), DIR/each.words.jsonl and DIR/each.seek.jsonl (a row for a question and one
of its pages found, to read every page by itself) and DIR/wide.json (the numbers of the searches).

Two checks first, and the program stops when one fails: among the paragraphs of SQuAD alone the two searches have to
find the pages stages 182 and 194 found (found.jsonl, found-seek.jsonl); among all the pages the search over the words
has to find the three pages stage 185 found (found.wide.jsonl).  --say names the halves whose numbers are counted and
said (a trial says the dev half only); --bytes N reads only the first N bytes of enwik9 (a trial; the check against
stage 185 is not made then).  Nothing is taught and nothing is chosen here.
"""
import argparse
import array
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for name in ("stage145", "stage156", "stage185", "stage193"):
    sys.path.insert(0, os.path.join(HERE, "..", name))
from text145 import HEAD, MB, TAIL, TEST, escape  # noqa: E402
import search156  # noqa: E402
from search156 import B, K1, unescape, words_of  # noqa: E402
from find185 import enwik_pages  # noqa: E402
from seek193 import KINDS, top  # noqa: E402

SIZE = TEST[1] - TEST[0]
THREE, DEEP = 3, 10
LAWS = ("words", "seek")
T0 = time.time()


def log(s):
    print("%s (%.0f s)" % (s, time.time() - T0), flush=True)


class Terms:
    """What BM25 needs of the pages for one kind of terms; only the terms the questions use are counted."""

    def __init__(self, name, kind, weight, asks):
        self.name, self.kind, self.weight = name, kind, weight
        self.vocab = {}
        for a in asks:
            for w in kind(a):
                self.vocab.setdefault(w, len(self.vocab))
        self.length = array.array("i")
        self.pw, self.pd, self.pt = array.array("i"), array.array("i"), array.array("i")

    def add(self, doc, ws):
        ts = self.kind(ws)
        self.length.append(len(ts))
        count = {}
        get = self.vocab.get
        for w in ts:
            j = get(w)
            if j is not None:
                count[j] = count.get(j, 0) + 1
        if count:
            self.pw.extend(count.keys())
            self.pt.extend(count.values())
            self.pd.extend([doc] * len(count))

    def level(self, docs):
        """The index over the first `docs` pages: (how many, d, val, ptr, idf)."""
        length = np.frombuffer(self.length, dtype=np.int32)[:docs].astype(np.float64)
        pd = np.frombuffer(self.pd, dtype=np.int32)
        end = int(np.searchsorted(pd, docs))  # the counts stand in the order of the pages
        w = np.frombuffer(self.pw, dtype=np.int32)[:end]
        order = np.argsort(w, kind="stable")
        df = np.bincount(w, minlength=len(self.vocab)).astype(np.float64)
        ptr = np.concatenate([[0], np.cumsum(df)]).astype(np.int64)
        d = pd[:end][order]
        t = np.frombuffer(self.pt, dtype=np.int32)[:end][order]
        del order
        mean = float(length.mean())
        val = np.empty(end, dtype=np.float64)
        for a in range(0, end, 1 << 24):  # in parts: the memory
            c = t[a:a + (1 << 24)].astype(np.float64)
            val[a:a + (1 << 24)] = c * (K1 + 1.0) / (c + K1 * (1.0 - B + B * length[d[a:a + (1 << 24)]] / mean))
        idf = np.log(1.0 + (docs - df + 0.5) / (df + 0.5))
        return dict(n=docs, d=d, val=val, ptr=ptr, idf=idf, counts=end)

    def scores(self, index, ask):
        s = np.zeros(index["n"])
        for w in set(self.kind(ask)):
            j = self.vocab[w]
            a, b = index["ptr"][j], index["ptr"][j + 1]
            if b > a:
                s[index["d"][a:b]] += index["idf"][j] * index["val"][a:b]
        return s


def search(terms, docs, asks, deep):
    """For every law: the `deep` pages found first for every question among the first `docs` pages."""
    index = {t.name: t.level(docs) for t in terms}
    weight = {t.name: t.weight for t in terms}
    by = {t.name: t for t in terms}
    out, score = {law: [] for law in LAWS}, {law: [] for law in LAWS}
    for ask in asks:  # the sums are added in the order of seek193.py
        s = by["words"].scores(index["words"], ask)
        f = top(s, deep)
        out["words"].append([int(i) for i in f])
        score["words"].append([round(float(s[i]), 4) for i in f])
        for name in ("pieces", "pairs"):
            s = s + weight[name] * by[name].scores(index[name], ask)
        f = top(s, deep)
        out["seek"].append([int(i) for i in f])
        score["seek"].append([round(float(s[i]), 4) for i in f])
    return out, score, {name: i["counts"] for name, i in index.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--taken", required=True)
    ap.add_argument("--enwik8", required=True)
    ap.add_argument("--enwik9", required=True)
    ap.add_argument("--found", required=True, help="found.jsonl of stage 182: the questions, their halves, the pages "
                                                   "the search over the words found among the paragraphs of SQuAD")
    ap.add_argument("--base-seek", required=True, help="found-seek.jsonl of stage 194: the pages of the new search")
    ap.add_argument("--wide", required=True, help="found.wide.jsonl of stage 185: the three pages of the search "
                                                  "over the words among all the pages")
    ap.add_argument("--bytes", type=int, default=0, help="a trial: only the first N bytes of enwik9")
    ap.add_argument("--many", type=int, default=DEEP, help="the pages of a search the cell reads for a question")
    ap.add_argument("--say", nargs="+", default=["dev", "test"], choices=("dev", "test"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    assert 1 <= args.many <= DEEP

    with open(args.taken) as fh:
        left = {json.loads(l)["sub"] for l in fh}
    valid = search156.library(args.dev, left, "dev")
    train = search156.library(args.train, left, "train")
    squad = valid + train
    question = {}
    for i, page in enumerate(valid):
        for uuid, q, a in page["asked"]:
            question[uuid] = (i, q, a)
    with open(args.found) as fh:
        rows = [r for r in map(json.loads, fh) if r["part"] in ("dev", "test")]
    with open(args.base_seek) as fh:
        seen = {r["uuid"]: r["found"] for r in map(json.loads, fh) if r["part"] in ("dev", "test")}
    assert rows and all(r["uuid"] in question and question[r["uuid"]][0] == r["home"] and
                        question[r["uuid"]][2] == r["obj"] and r["uuid"] in seen for r in rows), "the questions"
    asks = [words_of(unescape(question[r["uuid"]][1])) for r in rows]

    # the pages: the paragraphs of SQuAD as stage 156 orders them, then those of enwik9 as stage 185 takes them
    terms = [Terms(name, kind, weight, asks) for name, kind, weight in KINDS]
    title, text = [], []
    for page in squad:
        ws = words_of(unescape(page["text"]) + " " + page["title"])
        for t in terms:
            t.add(len(text), ws)
        title.append(page["title"])
        text.append(page["text"])
    log("the library: %d paragraphs of SQuAD (%d of its dev set first); the %d questions use %s" % (
        len(squad), len(valid), len(rows), ", ".join("%d %s" % (len(t.vocab), t.name) for t in terms)))
    base, _, _ = search(terms, len(squad), asks, DEEP)
    same = {"words": sum(f == r["found"][:DEEP] for f, r in zip(base["words"], rows)),
            "seek": sum(f == seen[r["uuid"]][:DEEP] for f, r in zip(base["seek"], rows))}
    first = {"words": sum(f[0] == r["found"][0] for f, r in zip(base["words"], rows)),
             "seek": sum(f[0] == seen[r["uuid"]][0] for f, r in zip(base["seek"], rows))}
    log("the check, the paragraphs of SQuAD alone: the search over the words finds the %d pages of stage 182 in "
        "their order for %d of %d questions (the first page for %d), the new search the %d pages of stage 194 for %d "
        "(the first page for %d)" % (DEEP, same["words"], len(rows), first["words"], DEEP, same["seek"],
                                     first["seek"]))
    if min(first.values()) < 0.99 * len(rows):
        log("the searches of stages 182 and 194 are not repeated: stopped")
        sys.exit(1)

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
    log("the larger library: %d pages -- the paragraphs of SQuAD and %d paragraphs of %d articles of enwik9%s; "
        "counts kept: %s" % (len(text), n, len(set(title[len(squad):])),
                             " (its first %d bytes)" % args.bytes if args.bytes else "",
                             ", ".join("%d of %s" % (len(t.pw), t.name) for t in terms)))
    wide, scores, counts = search(terms, len(text), asks, DEEP)
    del terms
    log("the larger library is searched: %d questions, two searches" % len(rows))

    # the check against stage 185: the three pages of the search over the words among all the pages
    agree = None
    if not args.bytes:
        there = {}
        with open(args.wide) as fh:
            for r in map(json.loads, fh):
                there.setdefault(r["uuid"], [None] * THREE)[r["rank"]] = (r["title"], r["text"])
        agree = sum([(title[i], text[i]) for i in f[:THREE]] == there[r["uuid"]]
                    for f, r in zip(wide["words"], rows))
        one = sum((title[f[0]], text[f[0]]) == there[r["uuid"]][0] for f, r in zip(wide["words"], rows))
        log("the check, all the pages: the search over the words finds the %d pages of stage 185 in their order for "
            "%d of %d questions (the first page for %d)" % (THREE, agree, len(rows), one))
        if one < 0.99 * len(rows):
            log("the search of stage 185 is not repeated: stopped")
            sys.exit(1)

    # the numbers of the searches
    numbers = dict(squad=len(squad), valid=len(valid), enwik9=n, pages=len(text), bytes=args.bytes, said=args.say,
                   same=same, first=first, agree=agree, counts=counts, laws={})
    for level, got, pages in (("base", base, len(squad)), ("wide", wide, len(text))):
        for law in LAWS:
            for part in args.say:
                keep = [(f, r) for f, r in zip(got[law], rows) if r["part"] == part]
                rank = [f.index(r["home"]) if r["home"] in f else 99 for f, r in keep]
                inside = [[r["obj"] in text[i] for i in f] for f, r in keep]
                share = lambda v: 100.0 * float(np.mean(v))
                said = dict(questions=len(keep), top1=share([x < 1 for x in rank]), top3=share([x < 3 for x in rank]),
                            top10=share([x < 10 for x in rank]), inside1=share([x[0] for x in inside]),
                            inside3=share([any(x[:3]) for x in inside]),
                            enwik1=share([f[0] >= len(squad) for f, _ in keep]),
                            enwik3=share([np.mean([i >= len(squad) for i in f[:3]]) for f, _ in keep]))
                numbers["laws"].setdefault(level, {}).setdefault(law, {})[part] = said
                log("%s (%d pages), %s, the %s half (%d questions): the paragraph of the question is the first found "
                    "for %.1f %%, among the first 3 for %.1f %%, 10 for %.1f %%; the answer stands in the first page "
                    "for %.1f %%, in one of 3 for %.1f %%; a paragraph of enwik9 is the first page for %.1f %%, of "
                    "the first 3 pages %.1f %% are" % (level, pages, law, part, len(keep), said["top1"], said["top3"],
                                                   said["top10"], said["inside1"], said["inside3"], said["enwik1"],
                                                   said["enwik3"]))

    # the pages the cell reads: the pages of the questions first, then what the two searches found, as they come
    number = {i: i for i in range(len(valid))}
    order = list(range(len(valid)))
    for k in range(len(rows)):
        for law in LAWS:
            for i in wide[law][k][:args.many]:
                if i not in number:
                    number[i] = len(order)
                    order.append(i)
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
        with open(os.path.join(args.out, "wlib8-%d" % k), "wb") as fh:
            fh.write(new)
        digests.append(hashlib.sha256(new).hexdigest())
        log("wlib8-%d: %d pages, they take %d bytes of %d; sha256 %s" % (
            k, sum(r["text"] == k for r in pages), len(t), SIZE, digests[-1]))
    with open(os.path.join(args.out, "wlib-pages.jsonl"), "w") as fh:
        for r in pages:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    for law in LAWS:
        with open(os.path.join(args.out, "found.%s.jsonl" % law), "w") as fh:
            for f, s, r in zip(wide[law], scores[law], rows):
                fh.write(json.dumps(dict(uuid=r["uuid"], part=r["part"], home=r["home"], obj=r["obj"],
                                         found=[number[i] for i in f[:args.many]], lib=f[:DEEP], score=s),
                                    ensure_ascii=False) + "\n")
        # every page found, alone: a row for a question and a page (pair182.py read --many 1 reads each by itself)
        with open(os.path.join(args.out, "each.%s.jsonl" % law), "w") as fh:
            for f, r in zip(wide[law], rows):
                for rank, i in enumerate(f[:args.many]):
                    fh.write(json.dumps(dict(uuid=r["uuid"], part=r["part"], home=r["home"], obj=r["obj"],
                                             found=[number[i]], rank=rank), ensure_ascii=False) + "\n")
    numbers.update(read=len(order), texts=len(texts), sha256=digests, many=args.many,
                   read_enwik9=sum(i >= len(squad) for i in order),
                   read_train=sum(len(valid) <= i < len(squad) for i in order))
    with open(os.path.join(args.out, "wide.json"), "w") as fh:
        json.dump(numbers, fh, indent=1)
    log("WIDE196 done: the cell is to read %d pages in %d texts (the %d pages of the questions, %d more paragraphs "
        "of SQuAD, %d paragraphs of enwik9) of the %d pages of the library" % (
            len(order), len(texts), len(valid), numbers["read_train"], numbers["read_enwik9"], len(text)))


if __name__ == "__main__":
    main()
