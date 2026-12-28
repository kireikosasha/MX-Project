"""Stage 193: the search by pieces of words.  Until now a question found its page by BM25 over whole words (stage
156): a word of the question written in another form ("founded" for "founder") counts for nothing, and the order of
the words counts for nothing.  Here the score of a page is a sum of three BM25 sums, every one counted by itself (its
own rarity of a term, its own length of a page; the constants of stage 156, not tuned):

    the words of the page                                           x 1
    the pieces of four signs of every word, "^word$" cut in fours   x 0.5
    the pairs of words that stand side by side                      x 0.25

The words of the title count as words of the page, as in stage 156.  Nothing is taught.  The three numbers (four
signs, 0.5, 0.25) were chosen on the dev half of the questions (README); the test half was not searched.

    python -I seek193.py --train train-v1.1.json --dev dev-v1.1.json --taken taken.jsonl \
        --probes school-probes.jsonl --sole sole8 --sole-probes sole-probes.jsonl --out DIR \
        --numbers DIR/seek.json [--say dev]

writes DIR/seek8 (sole8 with the page of every question replaced by the page the new search finds first; the
question and its answer stand under it as in sole8), DIR/seek-probes.jsonl (cond: seek; found: the page is the
paragraph of the question; inside: the answer stands in the page as it is written; same: the page is the one of
sole8), DIR/found.seek.jsonl (the three pages found first for every question) and the numbers of the search.  When
DIR/seek8 is there already it has to be the same text.  --say names the halves whose numbers are counted and said
(a trial says the dev half only).  A check first: the search over the words alone has to find the pages of sole8.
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
from text145 import HEAD, MB, TAIL, TEST, escape  # noqa: E402
import search156  # noqa: E402
from search156 import B, K1, unescape, words_of  # noqa: E402

SIZE = TEST[1] - TEST[0]
OPEN = b'<text xml:space="preserve">'
PIECE, PIECES, PAIRS = 4, 0.5, 0.25
T0 = time.time()


def log(s):
    print("%s (%.0f s)" % (s, time.time() - T0), flush=True)


def whole(ws):
    return ws


def pieces(ws):
    out = []
    for w in ws:
        v = "^" + w + "$"
        out.extend(v[i:i + PIECE] for i in range(max(1, len(v) - PIECE + 1)))
    return out


def pairs(ws):
    return [a + " " + b for a, b in zip(ws, ws[1:])]


KINDS = (("words", whole, 1.0), ("pieces", pieces, PIECES), ("pairs", pairs, PAIRS))


class Index:
    """BM25 over one kind of terms of the pages; only the terms the questions use are counted."""

    def __init__(self, docs, asks, kind):
        self.kind = kind
        vocab = {}
        for a in asks:
            for w in kind(a):
                vocab.setdefault(w, len(vocab))
        self.vocab = vocab
        n = len(docs)
        length = np.zeros(n)
        pw, pd, pt = [], [], []
        get = vocab.get
        for i, d in enumerate(docs):
            ts = kind(d)
            length[i] = len(ts)
            count = {}
            for w in ts:
                j = get(w)
                if j is not None:
                    count[j] = count.get(j, 0) + 1
            pw.extend(count.keys())
            pd.extend([i] * len(count))
            pt.extend(count.values())
        pw, pd, pt = np.array(pw, dtype=np.int64), np.array(pd, dtype=np.int64), np.array(pt, dtype=np.float64)
        order = np.argsort(pw, kind="stable")
        pw, self.pd, pt = pw[order], pd[order], pt[order]
        self.ptr = np.searchsorted(pw, np.arange(len(vocab) + 1))
        df = np.diff(self.ptr).astype(np.float64)
        self.idf = np.log(1.0 + (n - df + 0.5) / (df + 0.5))
        self.n = n
        self.val = pt * (K1 + 1.0) / (pt + K1 * (1.0 - B + B * length[self.pd] / float(length.mean())))

    def scores(self, ask):
        s = np.zeros(self.n)
        for w in set(self.kind(ask)):
            j = self.vocab[w]
            a, b = self.ptr[j], self.ptr[j + 1]
            if b > a:
                s[self.pd[a:b]] += self.idf[j] * self.val[a:b]
        return s


def top(s, k):
    """The k pages with the highest score, the best first (ties: the earlier page)."""
    kth = np.partition(s, len(s) - k)[len(s) - k]
    cand = np.flatnonzero(s >= kth)
    return cand[np.lexsort((cand, -s[cand]))][:k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--taken", required=True)
    ap.add_argument("--probes", required=True, help="school-probes.jsonl of the school of stage 145")
    ap.add_argument("--sole", required=True, help="sole8 of stage 168")
    ap.add_argument("--sole-probes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--numbers", required=True)
    ap.add_argument("--say", nargs="+", default=["dev", "test"], choices=("dev", "test"))
    args = ap.parse_args()

    valid, train, _ = search156.load(args)
    pages = valid + train
    home, question = {}, {}
    for i, page in enumerate(valid):
        for uuid, q, _ in page["asked"]:
            home[uuid], question[uuid] = i, q
    with open(args.sole, "rb") as fh:
        sole = fh.read()
    assert len(sole) == 100 * MB
    region = sole[TEST[0]:TEST[1]]
    with open(args.sole_probes) as fh:
        probes = [json.loads(l) for l in fh]
    assert all(a["at"] < b["at"] for a, b in zip(probes, probes[1:])), "the probes are not in the order of the text"
    asked = []  # what sole8 holds for every question: the paragraph found by stage 156, the question, the answer
    for p in probes:
        at = p["at"]
        a = region.rfind(OPEN, 0, at)
        assert a >= 0 and region.find(b"</text>", a, at) < 0
        begin = a + len(OPEN)
        end = region.find(b"\n\n", begin, at)
        q = region.rfind(b"\n\n", begin, at) + 2
        assert end > begin and region[at - 1:at] == b" " and region[at:at + p["length"]] == p["obj"].encode()
        assert region[q:at - 1].decode() == question[p["uuid"]], "the question is not the one of SQuAD"
        asked.append((region[begin:end], region[q:at - 1], region[at:at + p["length"]]))

    docs = [words_of(unescape(page["text"]) + " " + page["title"]) for page in pages]
    asks = [words_of(unescape(question[p["uuid"]])) for p in probes]
    index = {}
    for name, kind, _ in KINDS:
        index[name] = Index(docs, asks, kind)
        log("the library: %d paragraphs of SQuAD (%d of its dev set first); the %d questions use %d %s" % (
            len(pages), len(valid), len(probes), len(index[name].vocab), name))

    old, new = [], []
    for a in asks:
        s = index["words"].scores(a)
        old.append(top(s, 10))
        for name, _, weight in KINDS[1:]:
            s = s + weight * index[name].scores(a)
        new.append(top(s, 10))
    agree = sum(pages[int(f[0])]["text"].encode() == asked[k][0] for k, f in enumerate(old))
    log("the check: the search over the words alone finds the page of sole8 for %d of %d questions" % (
        agree, len(probes)))
    if agree < 0.99 * len(probes):
        log("the search of stage 156 is not repeated: stopped")
        sys.exit(1)

    numbers = dict(pages=len(pages), questions=len(probes), agree=agree, piece=PIECE, pieces=PIECES, pairs=PAIRS,
                   laws={})
    for law, found in (("words", old), ("seek", new)):
        said = {}
        for part in args.say:
            rows = []
            for k, (p, f) in enumerate(zip(probes, found)):
                if p["part"] != part:
                    continue
                f = [int(i) for i in f]
                own = home[p["uuid"]]
                there = [p["obj"] in pages[i]["text"] for i in f[:3]]
                rows.append(dict(first=f[0] == own, three=own in f[:3], ten=own in f, inside=there[0],
                                 inside3=any(there), same=pages[f[0]]["text"].encode() == asked[k][0]))
            said[part] = {key: 100.0 * float(np.mean([x[key] for x in rows])) for key in rows[0]}
            said[part]["questions"] = len(rows)
            log("%s, the %s half (%d questions): the paragraph of the question is the first found for %.1f %%, among "
                "the first three for %.1f %%, ten for %.1f %%; the answer stands in the first page for %.1f %%, in "
                "one of three for %.1f %%; the first page is the page of sole8 for %.1f %%" % (
                    law, part, len(rows), said[part]["first"], said[part]["three"], said[part]["ten"],
                    said[part]["inside"], said[part]["inside3"], said[part]["same"]))
        numbers["laws"][law] = said

    out, lines = bytearray(), []
    for k, (p, f) in enumerate(zip(probes, new)):
        i = int(f[0])
        text = pages[i]["text"].encode()
        head = (HEAD % (escape(pages[i]["title"]), k + 1, k + 1)).encode() + text + b"\n\n" + asked[k][1] + b" "
        lines.append(dict(uuid=p["uuid"], relation="squad", obj=p["obj"], cond="seek", form="plain",
                          at=len(out) + len(head), length=p["length"], in_passage=True, in_subject=False,
                          nth=p["nth"], split="test", part=p["part"], found=bool(i == home[p["uuid"]]),
                          inside=bool(asked[k][2] in text), source="squad", same=bool(text == asked[k][0])))
        out += head + asked[k][2] + TAIL
    assert len(out) <= SIZE, (len(out), SIZE)
    text = sole[:TEST[0]] + bytes(out) + b"\n" * (SIZE - len(out))
    assert len(text) == 100 * MB
    for r in lines:
        assert text[TEST[0] + r["at"]:TEST[0] + r["at"] + r["length"]] == r["obj"].encode()
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "seek8")
    if os.path.exists(path):
        with open(path, "rb") as fh:
            assert fh.read() == text, "%s is there and is another text" % path
        log("seek8 is there and is the same text")
    else:
        with open(path, "wb") as fh:
            fh.write(text)
    with open(os.path.join(args.out, "seek-probes.jsonl"), "w") as fh:
        for r in lines:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(args.out, "found.seek.jsonl"), "w") as fh:
        for p, f in zip(probes, new):
            for rank, i in enumerate(f[:3]):
                i = int(i)
                row = dict(uuid=p["uuid"], part=p["part"], rank=rank, own=bool(i == home[p["uuid"]]),
                           title=pages[i]["title"], text=pages[i]["text"])
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    numbers["sha256"] = hashlib.sha256(text).hexdigest()
    numbers["said"] = list(args.say)
    with open(args.numbers, "w") as fh:
        json.dump(numbers, fh, indent=1)
    log("seek8: %d questions, each alone on the page found first among %d pages; the pages take %d of %d bytes; "
        "sha256 %s" % (len(lines), len(pages), len(out), SIZE, numbers["sha256"]))
    log("SEEK193 done")


if __name__ == "__main__":
    main()
