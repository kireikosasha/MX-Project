"""Stage 123: the foreign memory of stage 122, counted once in the form of the cell's memory of the corpus.

For one order k (the context of the last k bytes, hashed as lm113.contexts does, not reaching over the start of a
document), the contexts that the cell can ask for are collected: those of every place of enwik8 that it reads (the
training text, valid and test, each computed as the cell computes it).  Then enwik9 beyond its first 100 MB is read in
pieces cut at the starts of documents, and the bytes that follow those contexts in it are counted.  A context the cell
never asks for is never needed, so the table of 900 MB holds only what enwik8 can look up.  It is saved like
cache114.Memory (order-K.*.npy), with the commonest and the second commonest follower of each context
(order-K.top1.npy, order-K.top2.npy, as second114.tops2_of).

    python build123.py --enwik8 PATH/enwik8 --enwik9 PATH/enwik9 --order 32 --out data/cache-foreign
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage114"))
import cache114 as cache  # noqa: E402
import second114  # noqa: E402
from cache114 import lm  # noqa: E402

MB = 10 ** 6
CHUNK = 45 * MB
U8 = np.uint64(8)


def asked_contexts(data, k, test):
    train_end, valid, test_range = cache.layout(data, test)
    parts = []
    for a, b in ((0, train_end), valid, test_range):
        t = cache.Text(data[a:b])
        parts.append(np.unique(lm.context_of(t, k) >> U8))
        del t
    return np.unique(np.concatenate(parts))


def merge(keys, counts, pending):
    keys = np.concatenate([keys] + [u for u, _ in pending])
    counts = np.concatenate([counts] + [c for _, c in pending])
    u, inv = np.unique(keys, return_inverse=True)
    return u, np.bincount(inv, weights=counts, minlength=len(u)).astype(np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enwik8", required=True)
    ap.add_argument("--enwik9", required=True)
    ap.add_argument("--order", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--test", default="standard")
    ap.add_argument("--foreign", type=int, default=900, help="MB of enwik9 beyond its first 100 MB")
    args = ap.parse_args()
    t0 = time.time()
    k = args.order
    os.makedirs(args.out, exist_ok=True)
    data = open(args.enwik8, "rb").read()
    asked = asked_contexts(data, k, args.test)
    del data
    lm.log("build123 order %d: %d contexts asked by enwik8 (%.0f s)" % (k, len(asked), time.time() - t0))
    keys, counts, pending = np.zeros(0, np.uint64), np.zeros(0, np.int64), []
    start, end = 100 * MB, (100 + args.foreign) * MB
    pos, met, read = start, 0, 0
    with open(args.enwik9, "rb") as fh:
        while pos < end:
            fh.seek(pos)
            raw = fh.read(min(CHUNK, end - pos))
            if pos + len(raw) < end:
                cut = raw.rfind(b"\n  <page>")
                if cut > 0:
                    raw = raw[:cut + 1]
            t = cache.Text(raw)
            z = lm.context_of(t, k)
            ctx = z >> U8
            at = np.searchsorted(asked, ctx).clip(0, len(asked) - 1)
            m = asked[at] == ctx
            del at, ctx
            u, c = np.unique((z[m] & lm.KEEP) | t.x[m].astype(np.uint64), return_counts=True)
            met += int(m.sum())
            read += t.n
            del z, m, t
            pending.append((u, c))
            if len(pending) >= 4:
                keys, counts = merge(keys, counts, pending)
                pending = []
            pos += len(raw)
            lm.log("  %d MB read, %.1f %% of places with an asked context, %d keys so far (%.0f s)" % (
                read // MB, 100 * met / read, len(keys), time.time() - t0))
    keys, counts = merge(keys, counts, pending)
    mem = cache.Memory(keys, counts.astype(np.uint32))
    name = "order-%d" % k
    mem.save(args.out, name)
    top1, top2 = second114.tops2_of(mem)
    np.save(os.path.join(args.out, name + ".top1.npy"), top1)
    np.save(os.path.join(args.out, name + ".top2.npy"), top2)
    lm.log("build123 order %d: %d keys, %d contexts, %d places counted of %d read (%.0f s)" % (
        k, len(mem.pair), len(mem.context), met, read, time.time() - t0))


if __name__ == "__main__":
    main()
