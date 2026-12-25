"""Stage 163: a school of sentences from elsewhere.  Questions that nobody wrote, as in stage 160, but the sentence
a question is made of does not stand on the page: it is a sentence of another paragraph that says something the page
says too.  The hole of stage 160 kept the words and the order of its own sentence, and the reader learned to match
words; here the page says the same thing in its own words.

cross8 -- enwik8 with its bytes 95..100 MB replaced by pages of such questions.  The pages are paragraphs of the
training set of SQuAD (the articles of the real questions of the valid megabyte are in its dev set and are not
touched).  A question is made so:

  the sentence   every sentence of every paragraph of the training set looks for a page: the paragraphs are ranked
                 by BM25 over the words of the sentence that are not small ones (search156.py, nothing is tuned),
                 the first eight are looked at, the paragraph of the sentence itself is passed over;
  the piece      a piece of the sentence that the page holds too, word for word: with a digit or capitalised (the
                 pieces of text160.py), or the rest -- one to three plain words in small letters (one word alone only
                 if it is rare: at most one paragraph of a hundred has it, and it is five letters long or longer).
                 The sentence of the page that holds the piece must say the same thing: the words it shares with the
                 twelve words of the sentence on each side of the piece (the words the question is made of; not
                 small ones, not of the piece) are two or more, their weights -- log(paragraphs / paragraphs with
                 the word) -- add up to --least or more, and they are less than 0.8 of such words (a sentence
                 written twice is a hole of stage 160).  A piece that stands in the title
                 of the article is not taken.  The kind is drawn with the weights of WEIGHTS among those that fit, and
                 of the pieces of the kind the longest is taken;
  the question   the question of text160.py: up to twelve words of the sentence on each side of the piece, each
                 dropped with the chance 0.2, a question word by the kind of the piece in the place of the piece or
                 first.

A sentence gives one question, to the first page that fits.  A page takes up to five questions with different
answers, the heaviest first; the pages with --fewest questions or more go into the text, those with more questions
first (among equals, in the order of the training set), until the region is full.

cross-probes.jsonl says where the answers stand.

    python -I text163.py --train train-v1.1.json --dev dev-v1.1.json --enwik8 enwik8 --taken taken.jsonl \\
        --probes school-probes.jsonl --out data
"""
import argparse
import hashlib
import json
import math
import os
import random
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage160"))
sys.path.insert(0, os.path.join(HERE, "..", "stage156"))
sys.path.insert(0, os.path.join(HERE, "..", "stage145"))
import text145 as T  # noqa: E402
import search156  # noqa: E402
import text160 as H  # noqa: E402

SIZE = T.TEST[1] - T.TEST[0]
PER = 5
LOOK = 8
WEIGHTS = {"digit": 4.0, "capital": 3.0, "lower": 2.0}
SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9&(])")
log = H.log


def content(s):
    return {w for w in search156.words_of(search156.unescape(s)) if w not in H.SMALL and len(w) > 1}


def sentences_of(text):
    """(start, end, the words that are not small) of the sentences of a paragraph."""
    out, at = [], 0
    for s in SPLIT.split(text):
        a = text.find(s, at)
        out.append((a, a + len(s), content(s)))
        at = a + len(s)
    return out


def lower_pieces(toks):
    """One to three plain words in small letters with no punctuation between them: [(i, j)]."""
    core = [t[1] for t in toks]
    n = len(toks)
    shut = [bool(t[2]) for t in toks]
    open_ = [bool(t[0]) for t in toks]
    plain = [bool(w) and w.isalpha() and w.islower() for w in core]
    out = []
    for i in range(n):
        if not plain[i] or core[i] in H.SMALL:
            continue
        for j in range(i + 1, min(i + 3, n) + 1):
            if not plain[j - 1] or (j - 1 > i and (shut[j - 2] or open_[j - 1])):
                break
            if core[j - 1] not in H.SMALL:
                out.append((i, j))
    return out


def answer_of(s, toks, i, j):
    """The piece as it stands in the sentence: from the core of its first word to the core of its last one."""
    words = [w for w in s.split(" ") if w]
    answer = " ".join(words[i:j])
    return answer[len(toks[i][0]):len(answer) - len(toks[j - 1][2])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--enwik8", required=True)
    ap.add_argument("--taken", required=True)
    ap.add_argument("--probes", required=True, help="school-probes.jsonl of the school of stage 145")
    ap.add_argument("--out", required=True)
    ap.add_argument("--least", type=float, default=14.0, help="the least weight of the shared words")
    ap.add_argument("--fewest", type=int, default=1, help="a page goes in with so many questions or more")
    args = ap.parse_args()
    valid, pages, _ = search156.load(args)
    with open(args.enwik8, "rb") as fh:
        e8 = fh.read()
    assert len(e8) == 100 * T.MB
    index = search156.Index(pages, False)
    weight = {w: math.log(index.n / len(ids)) for w, (ids, _) in index.posts.items()}
    rare = {w for w, (ids, _) in index.posts.items() if len(ids) * 100 <= index.n}
    sents = [sentences_of(p["text"]) for p in pages]
    titles = [search156.unescape(p["title"]).lower() for p in pages]
    log("%d paragraphs of the training set are the pages and give the sentences" % len(pages))
    rng = random.Random(163)
    found = [[] for _ in pages]  # per page: (weight, shared words, question, answer, kind, the sentences)
    asked = fit = 0
    for src in range(len(pages)):
        for s in SPLIT.split(pages[src]["text"]):
            toks = H.tokens_of(s)
            if not 8 <= len(toks) <= 70:
                continue
            pieces = H.pieces_of(toks, rng)
            pieces.pop("lower", None)
            mine = lower_pieces(toks)
            if mine:
                pieces["lower"] = mine
            cand = []
            for kind, spans in pieces.items():
                for i, j in spans:
                    if j - i > 7:
                        continue
                    a = answer_of(s, toks, i, j)
                    if not a or "\n" in a:
                        continue
                    if kind == "lower" and j - i == 1 and (a not in rare or len(a) < 5):
                        continue
                    core = [x[1] for x in toks]
                    rest = content(" ".join(core[max(i - 12, 0):i] + core[j:j + 12])) - content(a)
                    if len(rest) >= 3:
                        cand.append((kind, i, j, a, rest))
            if not cand:
                continue
            asked += 1
            whole = content(s)
            score = index.scores(" ".join(sorted(whole)))
            top = np.argpartition(-score, LOOK + 1)[:LOOK + 1]
            top = top[np.argsort(-score[top], kind="stable")]
            for k in top:
                k = int(k)
                if k == src or score[k] <= 0:
                    continue
                text = pages[k]["text"]
                fits = {}
                for kind, i, j, a, rest in cand:
                    if search156.unescape(a).lower() in titles[k]:
                        continue
                    best = None
                    for m in re.finditer(r"(?<![\w&;])" + re.escape(a) + r"(?![\w])", text):
                        for a0, a1, words in sents[k]:
                            if a0 <= m.start() < a1:
                                shared = rest & words
                                heavy = sum(weight.get(w, 0.0) for w in sorted(shared))  # the same sum in every run
                                if len(shared) >= 2 and len(shared) < 0.8 * len(rest) and heavy >= args.least and \
                                        (best is None or heavy > best[0]):
                                    best = (heavy, text[a0:a1], len(shared))
                                break
                    if best:
                        fits.setdefault(kind, []).append((i, j, a, best))
                if not fits:
                    continue
                kinds = sorted(fits)
                kind = rng.choices(kinds, [WEIGHTS[x] for x in kinds])[0]
                longest = max(j - i for i, j, _, _ in fits[kind])  # answers of people are longer than a word
                i, j, a, best = rng.choice([f for f in fits[kind] if f[1] - f[0] == longest])
                q = H.question_of(toks, i, j, kind, rng)
                if q is None:
                    break
                found[k].append((best[0], best[2], q, a, kind, best[1], s))
                fit += 1
                break
    every = [r[0] for f in found for r in f]
    log("%d sentences asked, %d found a page; the weight of the shared words is %s" % (asked, fit, ", ".join(
        "%d or more at %d" % (x, sum(w >= x for w in every)) for x in (8, 10, 12, 14, 16, 18, 20, 24))))
    out, n, kept = [], 0, []
    for k, page in enumerate(pages):
        mine, seen = [], set()
        for heavy, shared, q, a, kind, there, s in sorted(found[k], key=lambda r: -r[0]):
            if a.lower() in seen:
                continue
            seen.add(a.lower())
            mine.append(("cross-%d" % (n + len(mine)), q, a, kind, there, s, shared, heavy))
            if len(mine) == PER:
                break
        if len(mine) >= args.fewest:
            n += len(mine)
            mine = [("cross-%d-%d" % (k, x),) + m[1:] for x, m in enumerate(mine)]
            out.append((page["title"], page["text"], [m[:3] for m in mine], len(mine)))
            kept.append(mine)
    rich = sorted(range(len(out)), key=lambda k: -out[k][3])  # the pages with more questions first
    out, kept = [out[k] for k in rich], [kept[k] for k in rich]
    region, probes, used, count = T.region(out, SIZE, 1)
    flat = [m for mine in kept[:count] for m in mine]
    assert len(flat) == len(probes)
    kinds = {"digit": 0, "capital": 0, "lower": 0}
    for p, m in zip(probes, flat):
        p.update(split="test", part="taught", kind=m[3], shared=m[6], weight=round(m[7], 2))
        kinds[m[3]] += 1
    text = e8[:T.TEST[0]] + region
    assert len(text) == 100 * T.MB
    for r in probes:
        assert text[T.TEST[0] + r["at"]:T.TEST[0] + r["at"] + r["length"]] == r["obj"].encode()
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "cross8"), "wb") as fh:
        fh.write(text)
    with open(os.path.join(args.out, "cross-probes.jsonl"), "w") as fh:
        for r in probes:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    words = [len(p["obj"].split()) for p in probes]
    share = [p["shared"] for p in probes]
    heavy = sorted(p["weight"] for p in probes)
    log("cross8: %d paragraphs (%d of them got %d questions or more, %d questions in all), %d pages went in with %d "
        "questions: with a digit %d, "
        "capitalised %d, the rest %d; answers of one word %d, two %d, three %d, longer %d; the sentence of the "
        "question and the sentence of the page share 2 words at %d questions, 3 at %d, 4 or more at %d; the weight "
        "of the shared words: the least %.1f, the middle %.1f; %d bytes, "
        "the pages take %d of %d; sha256 %s" % (
            len(pages), len(out), args.fewest, n, count, len(probes), kinds["digit"],
            kinds["capital"], kinds["lower"], sum(w == 1 for w in words), sum(w == 2 for w in words),
            sum(w == 3 for w in words), sum(w > 3 for w in words), sum(x == 2 for x in share),
            sum(x == 3 for x in share), sum(x > 3 for x in share), heavy[0], heavy[len(heavy) // 2], len(text),
            used, SIZE,
            hashlib.sha256(text).hexdigest()))
    pick = random.Random(1).sample(range(len(flat)), min(24, len(flat)))
    for k in sorted(pick, key=lambda k: flat[k][7]):
        _, q, a, kind, there, s, shared, w = flat[k]
        log("an example (%s, %d shared, weight %.1f): %s | %s\n      the sentence: %s\n      the page: %s" % (
            kind, shared, w, q, a, s[:300], there[:300]))


if __name__ == "__main__":
    main()
