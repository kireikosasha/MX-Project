"""Stage 115, a probe before any network: would a memory of words tell the kept cell what its byte memories do not?

The memory of words is counted over the training text (0..90 MB) like the global memory of the cell, but its
context is the last words, without what stands between them (spaces, signs, brackets of markup):

  order 1: the start of the current word
  order 2: the last word, the start of the current word
  order 3: the two last words, the start of the current word
  order 4: the three last words, the start of the current word

A word is a run of letters, digits and bytes >= 0x80.  The memory predicts the bytes inside words and the first byte
after a word (the "start" is then the whole word).  The orders are blended as in PPM: p_o = (count + distinct * p_lower)
/ (total + distinct), from 1/256 up; the highest order whose context was seen is the bucket of the byte.

It is then mixed with the kept cell (its probability of the true byte, read on valid without learning):
p = (1 - lambda) * p_cell + lambda * p_words, lambda chosen for each bucket on the first half of valid from a grid
and judged on the second half.  The control is the same with a memory of bytes (contexts of 4, 8, 12 and 16 bytes, at
the same places): what any further counted memory mixed with the cell would give.  The rule is in README (stage 115).

    python probe115w.py --enwik8 PATH/enwik8 --keep data/models/A.keep data/models/B.keep
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "stage114"))
import cache114 as cache  # noqa: E402
import dyneval115  # noqa: E402
import probe115  # noqa: E402
import second114  # noqa: E402

U = np.uint64
P = int(probe115.P)
MOD = 2 ** 64
GRID = [0.0, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]


def log(s):
    print(s, flush=True)


def inverse(p):
    x = p
    for _ in range(7):
        x = x * (2 - p * x) % MOD
    return x


def mix(*parts):
    """A hash of several uint64 arrays (or scalars)."""
    h = U(0x243F6A8885A308D3)
    with np.errstate(over="ignore"):
        for p in parts:
            h = (h ^ np.asarray(p, dtype=U)) * U(0x9E3779B97F4A7C15)
            h = h ^ (h >> U(29))
        h = h * U(0xBF58476D1CE4E5B9)
        h = h ^ (h >> U(32))
    return h


class Words:
    """Hashes of substrings of x by prefix sums: hash[a, c) = P^(c-1) * (S[c] - S[a])."""

    def __init__(self, x):
        n = len(x)
        with np.errstate(over="ignore"):
            q = np.full(n, U(inverse(P)), U)
            q[0] = 1
            qpow = np.cumprod(q)
            self.S = np.zeros(n + 1, U)
            self.S[1:] = np.cumsum((x.astype(U) + U(1)) * qpow)
            del qpow, q
            p = np.full(n + 1, U(P), U)
            p[0] = 1
            self.Ppow = np.cumprod(p)
        w = ((x >= 48) & (x <= 57)) | ((x >= 65) & (x <= 90)) | ((x >= 97) & (x <= 122)) | (x >= 128)
        before = np.concatenate([[False], w[:-1]])
        self.covered = w | before
        self.wi = np.cumsum(w & ~before) - 1
        self.starts = np.flatnonzero(w & ~before)
        ends = np.flatnonzero(w & ~np.concatenate([w[1:], [False]])) + 1
        whole = self.sub(self.starts, ends)
        self.W = mix(whole, (ends - self.starts).astype(U))

    def sub(self, a, c):
        with np.errstate(over="ignore"):
            h = self.Ppow[np.maximum(c - 1, 0)] * (self.S[c] - self.S[a])
        return np.where(c > a, h, U(0))

    def prev(self, k, back):
        j = k - back
        return np.where(j >= 0, self.W[np.maximum(j, 0)], U(back))

    def keys(self, pos, order):
        k = self.wi[pos]
        a = self.starts[np.maximum(k, 0)]
        start = mix(self.sub(a, pos), (pos - a).astype(U))
        return mix(U(order), *[self.prev(k, b) for b in range(order - 1, 0, -1)], start)


def counted(key, follower, query, qfollow):
    """Count of the follower, total and distinct followers of each query context, among the counted ones."""
    with np.errstate(over="ignore"):
        comb = ((key >> U(8)) << U(8)) | follower.astype(U)
        q = ((query >> U(8)) << U(8)) | qfollow.astype(U)
    comb.sort()
    edge = np.concatenate([[0], np.flatnonzero(np.diff(comb)) + 1])
    count = np.diff(np.concatenate([edge, [len(comb)]]))
    run = comb[edge]
    del comb
    ctx = run >> U(8)
    cedge = np.concatenate([[0], np.flatnonzero(np.diff(ctx)) + 1])
    total = np.add.reduceat(count, cedge)
    distinct = np.diff(np.concatenate([cedge, [len(ctx)]]))
    ckeys = ctx[cedge]
    at = np.searchsorted(run, q).clip(0, len(run) - 1)
    c = np.where(run[at] == q, count[at], 0)
    qc = q >> U(8)
    at = np.searchsorted(ckeys, qc).clip(0, len(ckeys) - 1)
    seen = ckeys[at] == qc
    return c, np.where(seen, total[at], 0), np.where(seen, distinct[at], 0)


def blend(levels):
    p = np.full(len(levels[0][0]), 1 / 256)
    top = np.zeros(len(p), np.int64)
    for o, (c, t, d) in enumerate(levels, 1):
        ok = t > 0
        p = np.where(ok, (c + d * p) / np.maximum(t + d, 1), p)
        top = np.where(ok, o, top)
    return p, top


def judge(p_cell, p_mem, top, half):
    """Lambda for each bucket from the first half; bits of the second half with and without the memory."""
    lam = np.zeros(len(p_cell))
    chosen = {}
    for b in range(1, top.max() + 1):
        m = (top == b)
        m1 = m.copy()
        m1[half:] = False
        if not m1.any():
            continue
        cost = [-np.log2((1 - g) * p_cell[m1] + g * p_mem[m1]).sum() for g in GRID]
        chosen[b] = GRID[int(np.argmin(cost))]
        lam[m] = chosen[b]
    mixed = (1 - lam) * p_cell + lam * p_mem
    before = -np.log2(p_cell[half:]).mean()
    after = -np.log2(mixed[half:]).mean()
    return before, after, chosen, mixed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enwik8", required=True)
    ap.add_argument("--keep", nargs="+", required=True)
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    data = open(args.enwik8, "rb").read()
    t0 = time.time()
    k0 = torch.load(args.keep[0], weights_only=False)
    train_end, (lo, hi), _ = cache.layout(data, k0["test"])
    x = np.frombuffer(data[:hi], np.uint8)
    words = Words(x)
    pos = np.flatnonzero(words.covered & (words.wi >= 0))
    train_pos = pos[pos < train_end]
    valid_pos = pos[pos >= lo]
    vx = x[lo:hi]
    log("probe115w: %d covered places in the training text, %d of %d in valid (%.0f s)" % (
        len(train_pos), len(valid_pos), hi - lo, time.time() - t0))

    memories = {}
    levels = []
    for order in (1, 2, 3, 4):
        key = words.keys(train_pos, order)
        q = words.keys(valid_pos, order)
        levels.append(counted(key, x[train_pos], q, x[valid_pos]))
        del key
        log("  words order %d counted (%.0f s)" % (order, time.time() - t0))
    memories["words"] = blend(levels)
    del words
    levels = []
    for k in (4, 8, 12, 16):
        h = probe115.hash_of(x, k)
        levels.append(counted(h[train_pos], x[train_pos], h[valid_pos], x[valid_pos]))
        del h
        log("  bytes order %d counted (%.0f s)" % (k, time.time() - t0))
    memories["bytes"] = blend(levels)

    n = hi - lo
    half = n // 2
    place = np.zeros(n, bool)
    place[valid_pos - lo] = True
    results = {}
    for path in args.keep:
        model, k = dyneval115.load(path)
        lesson = second114.Lesson(cache.Text(data[lo:hi]), second114.split_features(k["cache"], "valid", k["pairs"]))
        p_cell = torch.exp(dyneval115.dynamic(model, lesson, "adam", 0.0)).double().numpy()
        log("  %s: cell %.4f bits on valid (%.0f s)" % (os.path.basename(path), -np.log2(p_cell).mean(),
                                                         time.time() - t0))
        for name, (p_v, top_v) in memories.items():
            p_mem = np.full(n, 1 / 256)
            top = np.zeros(n, np.int64)
            p_mem[valid_pos - lo] = p_v
            top[valid_pos - lo] = top_v
            before, after, chosen, mixed = judge(p_cell, p_mem, top, half)
            gain = 1 - after / before
            results.setdefault(name, []).append(gain)
            log("PROBEW %s %s second half: cell %.4f, with the memory %.4f: %.2f %% fewer bits; lambda %s" % (
                os.path.basename(path), name, before, after, 100 * gain,
                " ".join("%d:%g" % kv for kv in sorted(chosen.items()))))
            first = np.zeros(n, bool)
            starts = np.concatenate([[False], ~np.isin(vx[:-1], np.frombuffer(
                bytes(range(48, 58)) + bytes(range(65, 91)) + bytes(range(97, 123)) + bytes(range(128, 256)), np.uint8))])
            first[:] = starts & place
            sh = np.arange(n) >= half
            for cls, m in (("first byte of a word", first & sh), ("other covered", place & ~first & sh)):
                b0 = -np.log2(p_cell[m]).sum()
                b1 = -np.log2(mixed[m]).sum()
                log("      %-22s %5.1f %% of the bits of the half, %.2f %% fewer there" % (
                    cls, 100 * b0 / (before * (n - half)), 100 * (1 - b1 / b0)))
    w = float(np.mean(results["words"]))
    b = float(np.mean(results["bytes"]))
    log("PROBEW mean of the seeds: words %.2f %%, bytes (control) %.2f %%: %s" % (
        100 * w, 100 * b, "build the words into the cell" if w >= 0.01 and w - b >= 0.005 else "leave"))


if __name__ == "__main__":
    main()
