"""Stage 117, the second probe: search by meaning in the article being read (a continuous cache, Grave et al., 2017).

As knn117.py, but the keys searched are not those of the training text: they are the anchors (places after a space)
read before in the same article of valid.  The key is the whole LSTM output at the anchor (256 numbers, no PCA), the
value the next 8 bytes; an earlier anchor is a candidate only if its 8 bytes were all read before the anchor asking
(so nothing is seen ahead of time).  The 64 nearest candidates by L2 speak; with fewer candidates, those there are;
the first anchors of an article have no history and stay silent.  p_cache, the buckets, lambda and T chosen on the
first half of valid, the second half judging and the control with the values shuffled are those of knn117.py.  The
rule is in README (stage 117).

    python cache117.py --enwik8 PATH/enwik8 --keep A.keep B.keep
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
import knn117 as knn  # noqa: E402
from knn117 import SPAN, SPACE, WORD, cache, dyneval115, second114  # noqa: E402,F401


def nearest_in_article(h, qpos, doc, k, block=512):
    """For each anchor: the distances, the rows and a mask of the k nearest earlier anchors of the same article whose
    values were read in full before it."""
    m = len(qpos)
    d_out = np.full((m, k), np.inf, np.float32)
    i_out = np.zeros((m, k), np.int64)
    h = torch.from_numpy(h.astype(np.float32))
    sq = (h * h).sum(1)
    starts = np.flatnonzero(np.r_[True, doc[1:] != doc[:-1]])
    ends = np.r_[starts[1:], m]
    for a, b in zip(starts, ends):
        pos = qpos[a:b]
        hd, sd = h[a:b], sq[a:b]
        # the candidates of anchor i are the anchors j with pos[j] + SPAN <= pos[i]
        last = np.searchsorted(pos, pos - SPAN, side="right")  # j < last[i]
        for s in range(0, b - a, block):
            e = min(s + block, b - a)
            top = int(last[e - 1])
            if top == 0:
                continue
            dist = sd[s:e, None] + sd[None, :top] - 2 * hd[s:e] @ hd[:top].T
            ok = torch.arange(top)[None, :] < torch.from_numpy(last[s:e])[:, None]
            dist = torch.where(ok, dist.clamp(min=0), torch.full_like(dist, math.inf))
            kk = min(k, top)
            dv, iv = torch.topk(dist, kk, dim=1, largest=False)
            d_out[a + s:a + e, :kk] = dv.numpy()
            i_out[a + s:a + e, :kk] = iv.numpy() + a
    return d_out, i_out, np.isfinite(d_out)


def cache_places(d, v, mask, vx, qpos, temp, near_cuts):
    """knn117.knn_places with a mask of the neighbours that exist."""
    n = len(vx)
    m, k = d.shape
    tpos = qpos[:, None] + np.arange(SPAN)[None, :]
    inside = tpos < n
    tb = vx[np.minimum(tpos, n - 1)]
    alive = inside.copy()
    alive[:, 1:] &= np.cumprod(tb[:, :-1] != SPACE, axis=1).astype(bool)
    mk = torch.from_numpy(mask)
    eq = torch.from_numpy(v == tb[:, None, :]) & mk[:, :, None]
    pre = torch.zeros((m, k, SPAN + 1), dtype=torch.bool)
    pre[:, :, 0] = mk
    pre[:, :, 1:] = torch.cumprod(eq.to(torch.uint8), dim=2).bool()
    d1 = np.where(np.isfinite(d[:, :1]), d[:, :1], 0)
    dd = torch.from_numpy(np.where(mask, d - d1, 0).astype(np.float32))
    w = torch.ones_like(dd) if temp == math.inf else torch.exp(-dd / temp)
    w = w * mk.float()
    pre = pre.float()
    num = torch.einsum("mk,mkj->mj", w, pre[:, :, 1:]).numpy()
    den = torch.einsum("mk,mkj->mj", w, pre[:, :, :SPAN]).numpy()
    cnt = pre[:, :, :SPAN].sum(1).numpy()
    speak = alive & (den > 0)
    p = np.full(n, 1 / 256)
    bucket = np.zeros(n, np.int64)
    u = tpos[speak]
    p[u] = (num[speak] / den[speak]).astype(np.float64)
    jb = np.minimum(np.broadcast_to(np.arange(SPAN), (m, SPAN))[speak], 3)
    cb = np.digitize(cnt[speak], [4, 16, 64])
    db = np.broadcast_to(np.digitize(np.where(np.isfinite(d[:, 0]), d[:, 0], np.inf), near_cuts)[:, None],
                         (m, SPAN))[speak]
    bucket[u] = 1 + jb * 12 + cb * 3 + np.minimum(db, 2)
    return p, bucket


def evaluate(name, d, v, mask, vx, qpos, p_cell, first):
    n = len(vx)
    half = n // 2
    fin = d[:, 0][np.isfinite(d[:, 0])]
    near_cuts = np.quantile(fin, [1 / 3, 2 / 3])
    full = mask[:, -1]
    spread = d[full, -1] - d[full, 0]
    scale = float(np.median(spread)) if len(spread) else float(np.median(fin)) or 1.0
    temps = [math.inf] + [scale * f for f in (4, 2, 1, 0.5, 0.25, 0.125)]
    rng = np.random.default_rng(1)
    perm = rng.permutation(len(v))
    before = -np.log2(p_cell[half:]).mean()
    out = {}
    for kind, vv, mm in (("cache", v, mask), ("control", v[perm], mask[perm] & mask)):
        best = None
        for t in temps:
            p, bucket = cache_places(d, vv, mm, vx, qpos, t, near_cuts)
            first_half, second_half, mixed, lam = knn.judge(p_cell, p, bucket, half)
            if best is None or first_half < best[0]:
                best = (first_half, second_half, t, mixed, bucket, lam)
        _, after, t, mixed, bucket, lam = best
        gain = 1 - after / before
        out[kind] = gain
        sh = np.arange(n) >= half
        spoken = (bucket > 0) & sh
        parts = []
        for cls, m in (("first bytes of words", first & sh), ("places spoken for", spoken),
                       ("of them later in the word", spoken & ~first)):
            b0 = -np.log2(p_cell[m]).sum()
            b1 = -np.log2(mixed[m]).sum()
            parts.append("%s %.1f %% of the bits, %.2f %% fewer" % (cls, 100 * b0 / (before * (n - half)),
                                                                   100 * (1 - b1 / b0)))
        knn.log("CACHE %s %s second half: cell %.4f, with the cache %.4f: %.2f %% fewer bits; T %s; lambda mean %.3f;"
                " %s" % (name, kind, before, after, 100 * gain, "inf" if t == math.inf else "%.3g" % t,
                         lam[spoken].mean() if spoken.any() else 0.0, "; ".join(parts)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enwik8", required=True)
    ap.add_argument("--keep", nargs="+", required=True)
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--small", type=float, default=0)
    ap.add_argument("--cache", default="", help="instead of the folder named in the keep")
    ap.add_argument("--limit", type=int, default=0, help="a quick check: only the first N bytes of valid")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    data = open(args.enwik8, "rb").read()
    t0 = time.time()
    results = {}
    lesson = None
    for path in args.keep:
        model, k = dyneval115.load(path)
        grab = knn.Grab(model)
        folder = args.cache or os.path.join(os.path.dirname(os.path.abspath(path)), "..", "..", k["cache"])
        if lesson is None:
            train_end, (lo, hi), _ = cache.layout(data, k["test"], args.small)
            if args.limit:
                hi = lo + args.limit
            valid_t = cache.Text(data[lo:hi])
            feats = second114.split_features(folder, "valid", k["pairs"])
            if args.limit:
                feats = knn.head(feats, args.limit)
            lesson = second114.Lesson(valid_t, feats)
            vx = valid_t.x
            qpos = np.flatnonzero(valid_t.prev == SPACE)
            first = np.concatenate([[False], ~WORD[vx[:-1]]]) & WORD[vx]
            starts = cache.doc_starts(data[lo:hi])
            doc = np.searchsorted(starts, qpos, side="right")
            values = knn.values_of(vx, qpos)
            knn.log("cache117: %d bytes of valid, %d anchors in %d articles" % (len(vx), len(qpos), len(starts)))
        name = os.path.basename(path)
        ll, h = knn.valid_pass(model, grab, lesson, qpos)
        p_cell = np.exp(ll)
        d, i, mask = nearest_in_article(h, qpos, doc, args.k)
        v = values[i]
        knn.log("  %s: cell %.4f bits on valid; anchors with a history %.1f %%, with all %d neighbours %.1f %% (%.0f s)" % (
            name, -ll.mean() / math.log(2), 100 * mask[:, 0].mean(), args.k, 100 * mask[:, -1].mean(), time.time() - t0))
        results[name] = evaluate(name, d, v, mask, vx, qpos, p_cell, first)
    g = float(np.mean([r["cache"] for r in results.values()]))
    c = float(np.mean([r["control"] for r in results.values()]))
    knn.log("CACHE mean of the seeds: cache %.2f %%, control %.2f %%: %s" % (
        100 * g, 100 * c, "build the cache into the cell" if g >= 0.01 and g - c >= 0.005 else "leave"))


if __name__ == "__main__":
    main()
