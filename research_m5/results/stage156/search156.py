"""Stage 156: a search with no weights.  The paragraphs of SQuAD are the pages of a small library; a question finds
its page by BM25 over words (Robertson et al., 1994): a paragraph scores by the words it shares with the question,
rare words count more, long paragraphs are not favoured.  Everything is counted, nothing is taught; the constants are
the usual ones (k1 = 1.2, b = 0.75) and are not tuned.

    python -I search156.py --train train-v1.1.json --dev dev-v1.1.json --taken taken.jsonl --probes school-probes.jsonl

prints, for the real questions of the school of stage 145 (the valid megabyte: its dev half, or with --part test its
test half), how often the paragraph of the question is the first found, among the first 3, 5, 10 -- when the library
is the paragraphs of the articles the questions are about (--scope valid) and when it is all the paragraphs of SQuAD
(--scope all).  --title adds the words of the title of the article to the words of each of its paragraphs.
"""
import argparse
import json
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage145"))
from text145 import line  # noqa: E402

K1, B = 1.2, 0.75
WORD = re.compile(r"[a-z0-9]+")


def words_of(s):
    return WORD.findall(s.lower())


def unescape(s):
    return s.replace("&quot;", '"').replace("&gt;", ">").replace("&lt;", "<").replace("&amp;", "&")


def library(path, taken, source):
    """Every paragraph of a file of SQuAD whose article is not left out: dict(title, text, source, asked) where text
    is the paragraph as text145.py writes it and asked the (id, question, answer) of its questions that
    text145.py keeps, in its order."""
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)["data"]
    out = []
    for article in data:
        title = article["title"].replace("_", " ")
        if title in taken:
            continue
        for p in article["paragraphs"]:
            text = line(p["context"])
            asked = []
            for q in p["qas"]:
                question, answer = line(q["question"]), line(q["answers"][0]["text"])
                if answer and question and answer in text:
                    asked.append((q["id"], question, answer))
            out.append(dict(title=title, text=text, source=source, asked=asked))
    return out


class Index:
    """BM25 over the words of the pages."""

    def __init__(self, pages, title):
        docs = [words_of(unescape(p["text"]) + (" " + p["title"] if title else "")) for p in pages]
        self.n = len(docs)
        self.length = np.array([len(d) for d in docs], dtype=np.float64)
        self.mean = float(self.length.mean())
        posts = {}
        for i, d in enumerate(docs):
            count = {}
            for w in d:
                count[w] = count.get(w, 0) + 1
            for w, c in count.items():
                posts.setdefault(w, []).append((i, c))
        self.posts = {w: (np.array([i for i, _ in v], dtype=np.int64), np.array([c for _, c in v], dtype=np.float64))
                      for w, v in posts.items()}

    def scores(self, question):
        out = np.zeros(self.n)
        for w in set(words_of(unescape(question))):
            if w not in self.posts:
                continue
            ids, tf = self.posts[w]
            idf = math.log(1.0 + (self.n - len(ids) + 0.5) / (len(ids) + 0.5))
            out[ids] += idf * tf * (K1 + 1.0) / (tf + K1 * (1.0 - B + B * self.length[ids] / self.mean))
        return out

    def find(self, question, k):
        """The k pages with the highest score, the best first (ties: the earlier page)."""
        s = self.scores(question)
        order = np.lexsort((np.arange(self.n), -s))
        return order[:k]


def load(args):
    with open(args.taken) as fh:
        taken = {json.loads(l)["sub"] for l in fh}
    valid = library(args.dev, taken, "dev")
    train = library(args.train, taken, "train")
    with open(args.probes) as fh:
        probes = [p for p in map(json.loads, fh) if p["split"] == "valid"]
    return valid, train, probes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--taken", required=True)
    ap.add_argument("--probes", required=True, help="school-probes.jsonl of the school of stage 145")
    ap.add_argument("--part", default="dev", choices=("dev", "test"))
    args = ap.parse_args()
    valid, train, probes = load(args)
    probes = [p for p in probes if p["part"] == args.part]
    home, question = {}, {}
    for i, page in enumerate(valid):
        for uuid, q, _ in page["asked"]:
            home[uuid], question[uuid] = i, q
    print("the library: %d paragraphs of %d articles of the dev set of SQuAD, %d paragraphs of %d articles of its "
          "training set; %d questions of the %s half" % (
              len(valid), len({p["title"] for p in valid}), len(train), len({p["title"] for p in train}),
              len(probes), args.part))
    for scope, pages in (("valid", valid), ("all", valid + train)):
        for title in (False, True):
            index = Index(pages, title)
            ranks = []
            for p in probes:
                found = index.find(question[p["uuid"]], 10)
                hit = np.flatnonzero(found == home[p["uuid"]])
                ranks.append(int(hit[0]) if len(hit) else 99)
            ranks = np.array(ranks)
            print("  the library is %s (%d paragraphs), the title %s: the paragraph of the question is the first found "
                  "at %.1f %%, among the first 3 at %.1f %%, 5 at %.1f %%, 10 at %.1f %%" % (
                      "the articles of the questions" if scope == "valid" else "all of SQuAD", len(pages),
                      "counts" if title else "does not count", 100 * (ranks == 0).mean(), 100 * (ranks < 3).mean(),
                      100 * (ranks < 5).mean(), 100 * (ranks < 10).mean()))


if __name__ == "__main__":
    main()
