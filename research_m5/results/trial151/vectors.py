"""A trial: vectors of words made by counting, with no teaching.  For every word of a text: how often each of the
commonest words stands one or two words before it and after it (counted apart), turned into pointwise mutual
information (what is seen more often than chance; common contexts smoothed, rare pairs dropped), and brought to
a few numbers a word by a decomposition of the table (--svd) or by one fixed random projection.  Words that stand
in like places get like vectors.

    python vectors.py make --text PATH --size BYTES --out FILE.npz [--contexts 30000] [--dim 64 --svd 4] [--least 2]
    python vectors.py near --vectors FILE.npz WORD [WORD ...]
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, R + "/stage146")
import point146 as P  # noqa: E402
from point146 import IS_WORD, MAXLEN  # noqa: E402


def words_of(x):
    w = IS_WORD[x]
    at = np.flatnonzero(w & ~np.concatenate([[False], w[:-1]]))
    stops = np.concatenate([np.flatnonzero(~w), [len(x)]])
    run = stops[np.searchsorted(stops, at)] - at
    keep = run <= MAXLEN
    return at[keep], run[keep]


def make(args):
    t0 = time.time()
    with open(args.text, "rb") as fh:
        x = np.frombuffer(fh.read(args.size), dtype=np.uint8)
    at, run = words_of(x)
    ids = P.word_ids(x, at, run)
    uniq, inv, cnt = np.unique(ids, return_inverse=True, return_counts=True)
    order = np.argsort(-cnt, kind="stable")
    rank = np.empty(len(uniq), np.int64)
    rank[order] = np.arange(len(uniq))  # 0 for the commonest word
    tok = rank[inv]  # every word of the text as its rank
    rows = int((cnt >= args.least).sum())  # the words that get a vector: ranks 0..rows-1
    C = args.contexts
    print("VECTORS %s: %d bytes, %d words, %d different; %d get a vector (seen %d times or more), %d contexts (%.0f s)" % (
        args.text, len(x), len(tok), len(uniq), rows, args.least, C, time.time() - t0), flush=True)
    keys = []
    for off in (1, 2):
        a, b = tok[off:], tok[:-off]  # b stands off words before a
        for word, ctx, side in ((a, b, 0), (b, a, 1)):  # the word before; the word after
            ok = (word < rows) & (ctx < C)
            keys.append(word[ok] * (2 * C) + ctx[ok] + side * C)
    key, n = np.unique(np.concatenate(keys), return_counts=True)
    del keys
    r, c = key // (2 * C), key % (2 * C)
    n = n.astype(np.float64)
    total = n.sum()
    rs = np.bincount(r, n, rows)
    cs = np.bincount(c, n, 2 * C) ** args.smooth  # a common context counts for less than its share
    pmi = np.log(n / rs[r] / (cs[c] / cs.sum()))
    keep = (pmi > 0) & (n >= args.pair_least)
    r, c, v = r[keep], c[keep], pmi[keep].astype(np.float32)
    print("VECTORS: %d pairs counted, %d of them more often than chance (%.0f s)" % (len(key), len(r), time.time() - t0), flush=True)
    torch.manual_seed(args.seed)
    g = torch.Generator().manual_seed(args.seed)
    m = torch.sparse_coo_tensor(torch.from_numpy(np.stack([r, c])), torch.from_numpy(v), (rows, 2 * C)).coalesce()
    if args.svd:
        # the best args.dim directions of the counted table (a decomposition, nothing is taught)
        u, s, _ = torch.svd_lowrank(m, q=args.dim + 16, niter=args.svd)
        vec = u[:, :args.dim] * s[:args.dim].sqrt()[None, :]
    else:
        proj = (torch.randint(0, 2, (2 * C, args.dim), generator=g).float() * 2 - 1) / args.dim ** 0.5
        vec = torch.sparse.mm(m, proj)
    vec = vec / vec.norm(dim=1, keepdim=True).clamp_min(1e-6)
    np.savez(args.out, ids=uniq[order[:rows]], cnt=cnt[order[:rows]], vec=vec.numpy().astype(np.float16))
    print("VECTORS done: %d vectors of %d numbers: %s (%.0f s)" % (rows, args.dim, args.out, time.time() - t0), flush=True)


def near(args):
    k = np.load(args.vectors)
    ids, vec = k["ids"], k["vec"].astype(np.float32)
    # the words themselves are not kept: they are found again in a sample of the text
    with open(args.text, "rb") as fh:
        x = np.frombuffer(fh.read(args.size), dtype=np.uint8)
    at, run = words_of(x)
    wid = P.word_ids(x, at, run)
    first = {}
    for i in np.unique(wid, return_index=True)[1]:
        first[int(wid[i])] = bytes(x[at[i]:at[i] + run[i]]).decode("utf-8", "replace").lower()
    where = {int(v): i for i, v in enumerate(ids)}
    for word in args.words:
        b = np.frombuffer(word.encode() + b" ", dtype=np.uint8)
        q = int(P.word_ids(b, np.array([0]), np.array([len(b) - 1]))[0])
        if q not in where:
            print("%s: no vector" % word)
            continue
        sim = vec @ vec[where[q]]
        sim[k["cnt"] < args.least] = -1
        top = np.argsort(-sim)[1:13]
        print("%s (seen %d): %s" % (word, k["cnt"][where[q]], ", ".join("%s %.2f" % (first.get(int(ids[i]), "?"), sim[i]) for i in top)))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    m = sub.add_parser("make")
    m.add_argument("--text", required=True)
    m.add_argument("--size", type=int, default=90 * 10 ** 6)
    m.add_argument("--out", required=True)
    m.add_argument("--contexts", type=int, default=30000)
    m.add_argument("--dim", type=int, default=256)
    m.add_argument("--least", type=int, default=2)
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--smooth", type=float, default=0.75)
    m.add_argument("--svd", type=int, default=0, help="so many rounds of a decomposition in place of the random projection")
    m.add_argument("--pair-least", type=int, default=2, help="a pair seen fewer times is not counted")
    n = sub.add_parser("near")
    n.add_argument("--vectors", required=True)
    n.add_argument("--text", required=True)
    n.add_argument("--size", type=int, default=20 * 10 ** 6)
    n.add_argument("--least", type=int, default=30, help="only words seen so many times are shown")
    n.add_argument("words", nargs="+")
    args = ap.parse_args()
    make(args) if args.what == "make" else near(args)


if __name__ == "__main__":
    main()
