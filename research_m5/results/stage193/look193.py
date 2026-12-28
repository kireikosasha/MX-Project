"""Stage 193, the look before the rules: the search on the dev half only.  BM25 over the words of the pages (stage
156) next to the same sum over other kinds of terms -- the words with their endings cut, the beginnings of words,
the pieces of words, the pairs of words, the best sentence of a page -- alone and added to the words.  Nothing is
taught; the test half is not searched.

    python -I look193.py --train train-v1.1.json --dev dev-v1.1.json --taken taken.jsonl \
        --probes school-probes.jsonl --gold gold.json
"""
import argparse
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage145"))
sys.path.insert(0, os.path.join(HERE, "..", "stage156"))
import search156  # noqa: E402
from search156 import B, K1, unescape, words_of  # noqa: E402

T0 = time.time()


def whole(ws):
    return ws


def begin(n):
    return lambda ws: [w[:n] for w in ws if len(w) >= n]


def stem(ws):
    out = []
    for w in ws:
        for end in ("ing", "ed", "es", "s", "ly"):
            if len(w) > len(end) + 2 and w.endswith(end):
                w = w[:-len(end)]
                break
        out.append(w)
    return out


def piece(n):
    def f(ws):
        out = []
        for w in ws:
            v = "^" + w + "$"
            out.extend(v[i:i + n] for i in range(max(1, len(v) - n + 1)))
        return out
    return f


def pairs(ws):
    return [a + " " + b for a, b in zip(ws, ws[1:])]


class Index:
    """BM25 over one kind of terms; only the terms the questions use are counted."""

    def __init__(self, docs, asks, kind):
        self.q = [sorted(set(kind(a))) for a in asks]
        vocab = {}
        for q in self.q:
            for w in q:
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

    def scores(self, i):
        s = np.zeros(self.n)
        for w in self.q[i]:
            j = self.vocab[w]
            a, b = self.ptr[j], self.ptr[j + 1]
            if b > a:
                s[self.pd[a:b]] += self.idf[j] * self.val[a:b]
        return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--taken", required=True)
    ap.add_argument("--probes", required=True, help="school-probes.jsonl of the school of stage 145")
    ap.add_argument("--gold", required=True)
    args = ap.parse_args()
    valid, train, probes = search156.load(args)
    pages = valid + train
    home, question = {}, {}
    for i, page in enumerate(valid):
        for uuid, q, _ in page["asked"]:
            home[uuid], question[uuid] = i, q
    probes = [p for p in probes if p["part"] == "dev"]
    with open(args.gold) as fh:
        gold = json.load(fh)
    text = [unescape(p["text"]) for p in pages]
    docs = [words_of(unescape(p["text"]) + " " + p["title"]) for p in pages]
    asks = [words_of(unescape(question[p["uuid"]])) for p in probes]
    print("LOOK193: %d paragraphs of SQuAD, %d questions of the dev half (%.0f s)" % (
        len(docs), len(asks), time.time() - T0), flush=True)

    def measure(name, score_of):
        first = three = ten = holds = 0
        for i, p in enumerate(probes):
            s = score_of(i)
            top = np.argpartition(-s, 10)[:10]
            top = top[np.lexsort((top, -s[top]))]
            hit = np.flatnonzero(top == home[p["uuid"]])
            r = int(hit[0]) if len(hit) else 99
            first += r == 0
            three += r < 3
            ten += r < 10
            holds += any(g in text[top[0]] for g in gold[p["uuid"]])
        n = len(probes)
        print("  %-46s the paragraph of the question is the first %5.1f %%, among 3: %5.1f %%, among 10: %5.1f %%; "
              "the first page holds an answer of people as written %5.1f %%  (%.0f s)" % (
                  name, 100 * first / n, 100 * three / n, 100 * ten / n, 100 * holds / n, time.time() - T0),
              flush=True)

    words = Index(docs, asks, whole)
    measure("words (stage 156)", words.scores)
    kept = {}
    for name, kind in (("stems (ing, ed, es, s, ly cut)", stem), ("beginnings of 5", begin(5)),
                       ("pairs of words", pairs), ("pieces of 4", piece(4)), ("pieces of 5", piece(5))):
        other = kept[name] = Index(docs, asks, kind)
        measure(name + " alone", other.scores)
        for a in (0.25, 0.5, 1.0):
            measure("words + %.2f x %s" % (a, name), lambda i: words.scores(i) + a * other.scores(i))
    four, two = kept["pieces of 4"], kept["pairs of words"]
    sents, owner = [], []
    for i, t in enumerate(text):
        for s in re.split(r"(?<=[.!?]) ", t):
            ws = words_of(s)
            if ws:
                sents.append(ws)
                owner.append(i)
    owner = np.array(owner)
    print("  %d sentences (%.0f s)" % (len(sents), time.time() - T0), flush=True)
    sw, sp = Index(sents, asks, whole), Index(sents, asks, piece(4))

    def best(i, a=0.0):
        s = sw.scores(i)
        if a:
            s = s + a * sp.scores(i)
        out = np.zeros(len(docs))
        np.maximum.at(out, owner, s)
        return out

    def both(i):
        return words.scores(i) + 0.5 * four.scores(i)

    measure("words + 0.5 pieces + 0.25 pairs", lambda i: both(i) + 0.25 * two.scores(i))
    measure("words + 0.5 pieces + 0.15 pairs", lambda i: both(i) + 0.15 * two.scores(i))
    measure("words + 0.5 best sentence", lambda i: words.scores(i) + 0.5 * best(i))
    measure("words + 1.0 best sentence", lambda i: words.scores(i) + 1.0 * best(i))
    measure("words + 0.5 pieces + 0.5 best sentence", lambda i: both(i) + 0.5 * best(i))
    measure("words + 0.5 pieces + 0.5 best sentence (w+p)", lambda i: both(i) + 0.5 * best(i, 0.5))
    measure("words + 0.5 pieces + 1.0 best sentence (w+p)", lambda i: both(i) + 1.0 * best(i, 0.5))
    measure("the same + 0.15 pairs", lambda i: both(i) + 1.0 * best(i, 0.5) + 0.15 * two.scores(i))
    print("LOOK193 done (%.0f s)" % (time.time() - T0))


if __name__ == "__main__":
    main()
