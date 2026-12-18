"""Stage 115, a probe before any network: would memories of longer contexts tell the reader more?

The cell of stage 114 counts contexts of the corpus up to order 16 (global memory) and looks back in the
article up to order 24 (local memory).  This probe asks, on the valid text only (90..91 MB, as in all choices of
stage 114), how often a longer context would give a right guess where the longest context the cell already has
gives a wrong one or none:

- global: for each order k, the most common byte after the context of k bytes in the 90 MB of training text;
  the guess of an order list is that of its longest context seen in the training text;
- local: the byte after the last earlier occurrence of the context in the same article of the valid text.

It reads no network and no test text.  Contexts are hashes of 64 bits (56 for the counts); they do reach over the
start of a document here, unlike the cell (a few hundred contexts in the valid text).

    python probe115.py --enwik8 PATH/enwik8
"""
import argparse
import hashlib
import sys
import time

import numpy as np

SHA256 = "2b49720ec4d78c3c9fabaee6e4179a5e997302b3a70029f30f2d582218c024a8"
MB = 10 ** 6
P = np.uint64(0x9E3779B97F4A7C15)


def log(s):
    print(s, flush=True)


def doubled(h_a, h_b, b):
    """h_{a+b}[i] from h_a (context ending b bytes earlier) and h_b."""
    out = np.zeros_like(h_b)
    with np.errstate(over="ignore"):
        out[b:] = h_a[:-b] * (P ** np.uint64(b)) + h_b[b:]
    return out


def hash_of(x, k):
    """hash of the k bytes before each position (one order at a time, to keep the memory small)."""
    cur = np.concatenate([[np.uint64(0)], x[:-1].astype(np.uint64) + np.uint64(1)])
    acc, accl, width = None, 0, 1
    while True:
        if k & width:
            if acc is None:
                acc, accl = cur.copy(), width
            else:
                acc, accl = doubled(cur, acc, accl), accl + width
        if width * 2 > k:
            return acc
        cur = doubled(cur, cur, width)
        width *= 2


def global_guess(key, x, lo, hi, q):
    """Most common follower of each query key among positions lo..hi of x; -1 where unseen."""
    with np.errstate(over="ignore"):
        comb = (key[lo:hi] << np.uint64(8)) | x[lo:hi].astype(np.uint64)
    comb.sort(kind="stable")
    edge = np.flatnonzero(np.diff(comb)) + 1
    starts = np.concatenate([[0], edge])
    count = np.diff(np.concatenate([starts, [len(comb)]]))
    run = comb[starts]
    del comb
    k = run >> np.uint64(8)
    follower = (run & np.uint64(255)).astype(np.int64)
    kedge = np.concatenate([[0], np.flatnonzero(np.diff(k)) + 1])
    best = np.maximum.reduceat(count.astype(np.int64) * 256 + (255 - follower), kedge)
    keys = k[kedge]
    total = np.add.reduceat(count, kedge)
    qk = q >> np.uint64(8) << np.uint64(8) >> np.uint64(8)
    with np.errstate(over="ignore"):
        qk = (q << np.uint64(8)) >> np.uint64(8)
    at = np.searchsorted(keys, qk).clip(0, len(keys) - 1)
    seen = keys[at] == qk
    guess = np.where(seen, 255 - (best[at] & 255), -1)
    return guess, np.where(seen, best[at] >> 8, 0), np.where(seen, total[at], 0)


def local_guess(q, doc):
    """Follower of the last earlier occurrence of the same key in the same document; -1 where none."""
    with np.errstate(over="ignore"):
        k = q ^ (doc.astype(np.uint64) * np.uint64(0xD6E8FEB86659FD93))
    order = np.argsort(k, kind="stable")
    ks = k[order]
    prev = np.full(len(q), -1, dtype=np.int64)
    same = ks[1:] == ks[:-1]
    prev[order[1:][same]] = order[:-1][same]
    return prev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enwik8", required=True)
    args = ap.parse_args()
    t0 = time.time()
    data = open(args.enwik8, "rb").read()
    assert len(data) == 10 ** 8 and hashlib.sha256(data).hexdigest() == SHA256, "not enwik8"
    x = np.frombuffer(data[:91 * MB], dtype=np.uint8)
    lo, hi = 90 * MB, 91 * MB
    v = x[lo:hi].astype(np.int64)
    n = hi - lo
    starts = [0]
    at = data.find(b"\n  <page>", lo)
    while 0 <= at < hi:
        starts.append(at + 1 - lo)
        at = data.find(b"\n  <page>", at + 1)
    doc = np.zeros(n, dtype=np.int64)
    doc[np.array(starts[1:], dtype=np.int64)] = 1
    doc = np.cumsum(doc)
    log("valid %d bytes, %d documents" % (n, doc[-1] + 1))
    G = [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64]
    L = [8, 12, 16, 24, 32, 48, 64]
    gg, gc, hv = {}, {}, {}
    for k in G:
        hk = hash_of(x, k)
        hv[k] = hk[lo:hi].copy()
        g, c, tot = global_guess(hk, x, k, lo, hv[k])
        del hk
        gg[k], gc[k] = g, c
        seen = g >= 0
        log("global order %2d: seen %.4f  right when seen %.4f  right of all %.4f  (%.0f s)" % (
            k, seen.mean(), (g[seen] == v[seen]).mean() if seen.any() else 0, (g == v).mean(), time.time() - t0))
    lg = {}
    for k in L:
        prev = local_guess(hv[k] if k in hv else hash_of(x, k)[lo:hi], doc)
        g = np.where(prev >= 0, v[prev.clip(0)], -1)
        lg[k] = g
        seen = g >= 0
        log("local order %2d: seen %.4f  right when seen %.4f  right of all %.4f" % (
            k, seen.mean(), (g[seen] == v[seen]).mean() if seen.any() else 0, (g == v).mean()))

    def longest(table, orders):
        out = np.full(n, -1, dtype=np.int64)
        for k in orders:
            out = np.where(table[k] >= 0, table[k], out)
        return out

    def compare(name, a, b):
        ra, rb = a == v, b == v
        log("%s: right %.4f -> %.4f; newly right %.4f, newly wrong %.4f" % (
            name, ra.mean(), rb.mean(), (~ra & rb).mean(), (ra & ~rb).mean()))

    g16 = longest(gg, [k for k in G if k <= 16])
    for top in (20, 24, 32, 48, 64):
        compare("global longest up to 16 -> up to %d" % top, g16, longest(gg, [k for k in G if k <= top]))
    l24 = longest(lg, [k for k in L if k <= 24])
    for top in (32, 48, 64):
        compare("local longest up to 24 -> up to %d" % top, l24, longest(lg, [k for k in L if k <= top]))
    any_old = (g16 == v) | (l24 == v)
    for top in (24, 32, 64):
        new = (longest(gg, [k for k in G if k <= top]) == v) | (longest(lg, L) == v)
        log("right by a longest global (<=16) or local (<=24) guess %.4f; with global <=%d and local <=64 %.4f; "
            "newly right %.4f" % (any_old.mean(), top, new.mean(), (new & ~any_old).mean()))
    # where the longest global context of up to 16 is seen once or twice only (a weak guess), does order 24-64 help?
    for k in (24, 32, 64):
        s = gg[k] >= 0
        log("global order %d seen at %.4f: there the longest <=16 guess is right %.4f, the order %d guess %.4f" % (
            k, s.mean(), (g16[s] == v[s]).mean(), k, (gg[k][s] == v[s]).mean()))
    log("done in %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    sys.exit(main())
