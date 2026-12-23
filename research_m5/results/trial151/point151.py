"""A trial (below its bar, see README): the pointer of stage 146 (point146.py, unchanged) whose search of the page also tells
every candidate how the word looks (--shape: digits, a year, capitals, its length, whether it begins a sentence, what
stands around it) and how the sentence it stands in answers the line of the point (--sentence: the words of the line
found in the sentence of the candidate, counted by how rare they are; against the best sentence of the page), and
what kind of word it is (--vectors FILE: the vector of the word made by counting, vectors.py, and how like it
is to the first words of the line of the point).  No weights in these numbers; the pointer learns to use them with the net it already has for the search.

    python point151.py [--shape] [--sentence] [--vectors FILE] teach ...   (the arguments of point146.py)
    python point151.py [--shape] [--sentence] [--vectors FILE] read ...
"""
import os
import sys

import numpy as np
import torch

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(R, "stage146"))
import point146 as P  # noqa: E402
from point146 import CANDS, GO, LINE, MAXLEN  # noqa: E402

SHAPE = "--shape" in sys.argv
SENT = "--sentence" in sys.argv
VEC = sys.argv[sys.argv.index("--vectors") + 1] if "--vectors" in sys.argv else None
KS, KT = 16, 3
VD, VL = 64, 8  # the numbers of a counted vector; the first words of the line a candidate is compared with
KV = VD + 1 + 4 + 1
ARTICLES = (b"the", b"a", b"an")
PREPS = (b"in", b"on", b"at", b"of", b"by", b"to", b"from", b"with", b"for", b"during", b"since", b"until", b"after",
         b"before", b"about", b"into", b"between", b"through", b"under", b"over", b"around", b"near", b"as")
GAP = 6  # the bytes between two words that are looked at


def ids_of(group):
    """The numbers point146.word_ids gives to these words."""
    x = np.frombuffer(b" ".join(group) + b" ", dtype=np.uint8)
    at = np.concatenate([[0], np.cumsum([len(g) + 1 for g in group])[:-1]])
    return P.word_ids(x, at, np.array([len(g) for g in group]))


def table_of(x, at, run, ids):
    """For every word of a text (where it begins, its length, its number): how it looks [n, KS], the first and the
    last word of its sentence."""
    x = np.asarray(x)
    at, run = at.astype(np.int64), run.astype(np.int64)
    n = len(at)
    j = np.arange(MAXLEN)[None, :]
    inside = j < run[:, None]
    b = np.where(inside, x[np.minimum(at[:, None] + j, len(x) - 1)], 0)
    digit = (b >= 48) & (b <= 57)
    upper = (b >= 65) & (b <= 90)
    alldig = (digit | ~inside).all(1)
    hasdig = digit.any(1)
    year = alldig & (run == 4) & ((b[:, 0] == 49) | (b[:, 0] == 50))
    cap = upper[:, 0]
    allcap = (upper | ~inside).all(1) & (run >= 2)
    end = at + run
    gap = np.concatenate([[GAP + 1], at[1:] - end[:-1]])  # the bytes between the word before and this word
    g = np.arange(GAP)[None, :]
    start = np.concatenate([[0], end[:-1]])
    between = np.where(g < gap[:, None], x[np.minimum(start[:, None] + g, len(x) - 1)], 0)
    stop = (between == 46) | (between == 33) | (between == 63)
    space = (between == 32) | (between == 10)
    bound = (stop[:, :-1] & space[:, 1:]).any(1) | (between == 10).any(1) | (gap > GAP)
    bound[0] = True
    near = (gap == 1) & ~bound  # one byte between the word before and this word, in one sentence
    prev = lambda v: np.concatenate([[False], v[:-1]])
    nxt = lambda v: np.concatenate([v[1:], [False]])
    before = x[np.maximum(at - 1, 0)]
    after = x[np.minimum(end, len(x) - 1)]
    art, prep = np.isin(ids, ids_of(ARTICLES)), np.isin(ids, ids_of(PREPS))
    shape = np.stack([
        alldig, hasdig, year, cap, allcap, np.minimum(run, 20) / 20.0, bound,
        prev(cap) & near, prev(alldig) & near, prev(art) & ~bound, prev(prep) & ~bound,
        np.isin(before, (34, 39, 40, 91, 59)), np.isin(after, (44, 46, 59, 58, 41, 93, 33, 63)),
        art | prep,
        # the last two look at the next word: they are not given to the candidate that stands right before the point
        nxt(cap & near), nxt(alldig & near)], 1).astype(np.float32)
    assert shape.shape[1] == KS
    idx = np.arange(n)
    first = np.maximum.accumulate(np.where(bound, idx, 0))
    last = np.minimum.accumulate(np.where(nxt(bound) | (idx == n - 1), idx, n - 1)[::-1])[::-1]
    return shape, first, last


def extra(points, words, pts):
    if not hasattr(words, "shape151"):
        w = points.words
        words.shape151, words.first151, words.last151 = table_of(points.x, points.at[w], points.run[w], words.id)
    nw, first, line = points.before[pts], points.page_first[pts], words.line[pts]
    idx = nw[:, None] - 1 - np.arange(GO)[None, :]
    ok = idx >= first[:, None]
    idc = np.clip(idx, 0, max(len(words.id) - 1, 0))
    out = []
    if SHAPE:
        s = words.shape151[idc[:, :CANDS]] * ok[:, :CANDS, None]
        s[:, 0, KS - 2:] = 0.0  # the word after the nearest candidate is the point itself
        out.append(s)
    if SENT:
        inl = ok & (idx >= line[:, None])
        ids = words.id[idc]
        rare = np.where(ok, words.rare[idc], 0.0)
        match = ((ids[:, :, None] == ids[:, None, :LINE]) & inl[:, None, :LINE]).any(-1) & ok & ~inl
        a = np.where(match, rare, 0.0)
        c = np.concatenate([np.zeros((len(pts), 1), np.float32), np.cumsum(a, 1)], 1)  # c[:, k]: the sum of a[:, :k]
        cand = idc[:, :CANDS]
        # the sentence of a candidate, in steps back from the point: from lo (its last word) to hi (its first word)
        lo = np.clip(nw[:, None] - 1 - words.last151[cand], 0, GO - 1)
        hi = np.clip(nw[:, None] - 1 - np.maximum(words.first151[cand], first[:, None]), 0, GO - 1)
        rows = np.arange(len(pts))[:, None]
        score = np.where(ok[:, :CANDS] & ~inl[:, :CANDS], c[rows, hi + 1] - c[rows, lo], 0.0)
        best = score.max(1, keepdims=True)
        out.append(np.stack([np.log1p(score), score / (best + 1e-6), (score >= best - 1e-6) & (best > 0)], -1))
    if VEC:
        if not hasattr(words, "vrow151"):
            k = np.load(VEC)
            ids, vec = k["ids"], k["vec"].astype(np.float32)
            assert vec.shape[1] == VD
            order = np.argsort(ids)
            pos = np.minimum(np.searchsorted(ids[order], words.id), len(ids) - 1)
            words.vrow151 = np.where(ids[order][pos] == words.id, order[pos], len(ids))  # the last row: no vector
            words.vtab151 = np.concatenate([vec / np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-6),
                                            np.zeros((1, VD), np.float32)])
        none = len(words.vtab151) - 1
        rows = np.where(ok[:, :CANDS], words.vrow151[idc[:, :CANDS]], none)
        v = words.vtab151[rows]  # [B, CANDS, VD]: the vector of the word of the candidate, of length one
        lw = line[:, None] + np.arange(VL)[None, :]  # the first words of the line of the point, where they stand before it
        lrows = np.where(lw < nw[:, None], words.vrow151[np.clip(lw, 0, max(len(words.id) - 1, 0))], none)
        cos = np.einsum("bnd,bkd->bnk", v, words.vtab151[lrows])
        out += [v * 4.0, (rows != none)[..., None], cos[:, :, :4], cos.max(-1, keepdims=True)]
    return np.concatenate(out, -1).astype(np.float32)


_nf, _search = P.nf_of, P.search
MORE = (KS if SHAPE else 0) + (KT if SENT else 0) + (KV if VEC else 0)


def nf_of(prefix, relative):
    return _nf(prefix, relative) + MORE


def search(points, words, pts, prefix=False, relative=False):
    f = _search(points, words, pts, prefix, relative)
    return torch.cat([f, torch.from_numpy(extra(points, words, pts))], -1) if MORE else f


if __name__ == "__main__":
    P.nf_of, P.search = nf_of, search
    sys.argv = [a for a in sys.argv if a not in ("--shape", "--sentence", "--vectors", VEC)]
    print("POINT151: the search gives %d numbers more (%s)" % (MORE, " ".join(
        n for n, on in (("shape", SHAPE), ("sentence", SENT), ("vectors", VEC)) if on) or "nothing"), flush=True)
    P.main()
