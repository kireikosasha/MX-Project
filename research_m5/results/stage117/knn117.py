"""Stage 117, a probe before any training: search by meaning.  Would the places of the training text where the
kept cell was in a state like its state now tell it the next word better than its memories of exact contexts?

The memories of the cell (stages 113-114) look things up by the exact last bytes.  This probe looks them up by the
state of the reader: before each word (every place whose previous byte is a space, an "anchor") the LSTM output h
(256 numbers) is the key, and the next 8 bytes of the text are the value.  The keys of the training text (all 11
pieces of 8 MB, 0..88 MB, read piece by piece, the memory features of each piece counted without its own documents
as in training) are searched for the k = 64 nearest to the key of each anchor of valid (L2 after PCA to 64 numbers,
fitted on the first piece read; exact search, faiss IndexFlatL2).

From the neighbours, for the first byte of the anchor and the next ones up to the next space (at most 8 bytes):
p_knn(byte j) = sum of w_k over the neighbours whose value agrees with the text so far and has this byte at j,
divided by the sum of w_k over the neighbours that agree so far; w_k = exp(-(d_k - d_1) / T).  This is kNN-LM
(Khandelwal et al., 2020) at the level of bytes, with the prefix already read as a filter.

Mixing is as in probe115w.py: p = (1 - lambda) * p_cell + lambda * p_knn, lambda for each bucket (place in the word
0, 1, 2, 3+; agreeing neighbours 1-3, 4-15, 16-63, 64; tercile of the nearest distance) chosen on the first half of
valid from a grid, T chosen on the first half as well; judged on the second half.  The control is the same with
the values of the neighbours shuffled between anchors (no information, same fitting): what the fitting alone gives.
The rule is in README (stage 117).

    python knn117.py --enwik8 PATH/enwik8 --keep A.keep B.keep
"""
import argparse
import math
import os
import sys
import time

import faiss
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage115"))
sys.path.insert(0, os.path.join(HERE, "..", "stage114"))
import cache114 as cache  # noqa: E402
import dyneval115  # noqa: E402
import second114  # noqa: E402

GRID = [0.0, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
SPAN = 8
SPACE = 32
WORD = np.zeros(256, bool)
WORD[list(range(48, 58)) + list(range(65, 91)) + list(range(97, 123)) + list(range(128, 256))] = True


def log(s):
    print(s, flush=True)


class Grab:
    """Keeps the output of the LSTM of the last call."""

    def __init__(self, model):
        self.h = None
        model.lstm.register_forward_hook(self)

    def __call__(self, module, inputs, output):
        self.h = output[0].detach()


@torch.no_grad()
def valid_pass(model, grab, lesson, anchors):
    """As dyneval115.dynamic with rate 0 (one stream, pieces of 128): log p of every byte, h at the anchors."""
    n = lesson.n
    rank = np.full(n, -1, np.int64)
    rank[anchors] = np.arange(len(anchors))
    rank = torch.from_numpy(rank)
    ll = torch.zeros(n)
    h_out = torch.zeros(len(anchors), grab_size(model))
    model.train()
    state = None
    for s in range(0, n, dyneval115.STEPS):
        idx = torch.arange(s, min(s + dyneval115.STEPS, n))[None, :]
        l, _, state = second114.read(model, lesson, idx, state)
        ll[idx[0]] = l[0]
        r = rank[idx[0]]
        m = r >= 0
        h_out[r[m]] = grab.h[0][m]
    return ll.double().numpy(), h_out.numpy()


@torch.no_grad()
def train_pass(model, grab, lesson, anchors, streams=64, steps=256, warm=1024):
    """As second114.evaluate_stream: h at the anchors of a training piece."""
    n = lesson.n
    rank = np.full(n, -1, np.int64)
    rank[anchors] = np.arange(len(anchors))
    rank = torch.from_numpy(rank)
    h_out = torch.zeros(len(anchors), grab_size(model))
    model.eval()
    part = -(-n // streams)
    idx_all = torch.arange(streams)[:, None] * part - warm + torch.arange(part + warm)[None, :]
    ok_all = (idx_all >= 0) & (idx_all < n) & (torch.arange(part + warm)[None, :] >= warm)
    idx_all = idx_all.clamp(0, n - 1)
    state = None
    for s in range(0, part + warm, steps):
        idx, ok = idx_all[:, s:s + steps], ok_all[:, s:s + steps]
        _, _, state = second114.read(model, lesson, idx, state)
        r = torch.where(ok, rank[idx], torch.full_like(idx, -1))
        m = r >= 0
        h_out[r[m]] = grab.h[m]
    return h_out.numpy()


def grab_size(model):
    return model.lstm.hidden_size


def values_of(x, anchors):
    v = np.zeros((len(anchors), SPAN), np.uint8)
    for j in range(SPAN):
        pos = anchors + j
        ok = pos < len(x)
        v[ok, j] = x[pos[ok]]
    return v


def head(f, size):
    """The features of the first size bytes (cache.cut and the guesses)."""
    g = cache.cut(f, 0, size)
    for a in ("gt", "lt", "g2"):
        if hasattr(f, a):
            setattr(g, a, getattr(f, a)[:size])
    return g


class Pca:
    def __init__(self, h, dim, seed=0):
        rng = np.random.default_rng(seed)
        s = h[rng.choice(len(h), min(len(h), 200000), replace=False)].astype(np.float64)
        self.mean = s.mean(0)
        w, u = np.linalg.eigh(np.cov(s - self.mean, rowvar=False))
        self.w = u[:, ::-1][:, :dim].astype(np.float32)
        self.kept = float(w[::-1][:dim].sum() / w.sum())

    def __call__(self, h):
        return np.ascontiguousarray(((h - self.mean.astype(np.float32)) @ self.w).astype(np.float32))


class Search:
    """The k nearest keys of the training text so far for each anchor of valid, merged piece by piece."""

    def __init__(self, queries, k):
        self.q, self.k = queries, k
        self.d = np.full((len(queries), k), np.inf, np.float32)
        self.v = np.zeros((len(queries), k, SPAN), np.uint8)

    def add(self, keys, values):
        index = faiss.IndexFlatL2(keys.shape[1])
        index.add(keys)
        d, i = index.search(self.q, self.k)
        d_all = np.concatenate([self.d, d], 1)
        v_all = np.concatenate([self.v, values[i]], 1)
        best = np.argsort(d_all, 1, kind="stable")[:, :self.k]
        self.d = np.take_along_axis(d_all, best, 1)
        self.v = np.take_along_axis(v_all, best[:, :, None], 1)


def knn_places(d, v, vx, qpos, temp, near_cuts):
    """p_knn of the true byte and the bucket of every valid place an anchor speaks for (others: bucket 0)."""
    n = len(vx)
    m, k = d.shape
    tpos = qpos[:, None] + np.arange(SPAN)[None, :]
    inside = tpos < n
    tb = vx[np.minimum(tpos, n - 1)]
    alive = inside.copy()
    alive[:, 1:] &= np.cumprod(tb[:, :-1] != SPACE, axis=1).astype(bool)
    eq = torch.from_numpy(v == tb[:, None, :])
    pre = torch.ones((m, k, SPAN + 1), dtype=torch.bool)
    pre[:, :, 1:] = torch.cumprod(eq.to(torch.uint8), dim=2).bool()
    dd = torch.from_numpy(d - d[:, :1])
    w = torch.ones_like(dd) if temp == math.inf else torch.exp(-dd / temp)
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
    db = np.broadcast_to(np.digitize(d[:, 0], near_cuts)[:, None], (m, SPAN))[speak]
    bucket[u] = 1 + jb * 12 + cb * 3 + db
    return p, bucket


def judge(p_cell, p_mem, bucket, half):
    """Lambda for each bucket from the first half; bits of both halves with the mixture."""
    lam = np.zeros(len(p_cell))
    for b in np.unique(bucket[bucket > 0]):
        m = bucket == b
        m1 = m.copy()
        m1[half:] = False
        if not m1.any():
            continue
        cost = [-np.log2((1 - g) * p_cell[m1] + g * p_mem[m1]).sum() for g in GRID]
        lam[m] = GRID[int(np.argmin(cost))]
    mixed = (1 - lam) * p_cell + lam * p_mem
    return -np.log2(mixed[:half]).mean(), -np.log2(mixed[half:]).mean(), mixed, lam


def evaluate(name, search, vx, qpos, p_cell, first, tag):
    n = len(vx)
    half = n // 2
    near_cuts = np.quantile(search.d[:, 0], [1 / 3, 2 / 3])
    scale = float(np.median(search.d[:, -1] - search.d[:, 0])) or 1.0
    temps = [math.inf] + [scale * f for f in (4, 2, 1, 0.5, 0.25, 0.125)]
    rng = np.random.default_rng(1)
    shuffled = search.v[rng.permutation(len(search.v))]
    before = -np.log2(p_cell[half:]).mean()
    out = {}
    for kind, v in (("knn", search.v), ("control", shuffled)):
        best = None
        for t in temps:
            p, bucket = knn_places(search.d, v, vx, qpos, t, near_cuts)
            first_half, second_half, mixed, lam = judge(p_cell, p, bucket, half)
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
        log("KNN %s %s %s second half: cell %.4f, with the search %.4f: %.2f %% fewer bits; T %s; lambda mean %.3f;"
            " %s" % (tag, name, kind, before, after, 100 * gain, "inf" if t == math.inf else "%.3g" % t,
                     lam[spoken].mean() if spoken.any() else 0.0, "; ".join(parts)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enwik8", required=True)
    ap.add_argument("--keep", nargs="+", required=True)
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--pieces", type=int, default=11, help="how many pieces of the training text, the last first")
    ap.add_argument("--report", type=int, nargs="+", default=[1, 2, 4, 8, 11])
    ap.add_argument("--small", type=float, default=0, help="a quick check on a miniature (needs its own --cache)")
    ap.add_argument("--cache", default="", help="instead of the folder named in the keep")
    ap.add_argument("--piece", type=float, default=8)
    ap.add_argument("--limit", type=int, default=0, help="a quick check: only the first N bytes of valid")
    args = ap.parse_args()
    threads = int(os.environ.get("OMP_NUM_THREADS", "1"))
    torch.set_num_threads(threads)
    faiss.omp_set_num_threads(threads)
    data = open(args.enwik8, "rb").read()
    t0 = time.time()
    models = []
    for path in args.keep:
        model, k = dyneval115.load(path)
        folder = args.cache or os.path.join(os.path.dirname(os.path.abspath(path)), "..", "..", k["cache"])
        models.append(dict(name=os.path.basename(path), model=model, grab=Grab(model), pairs=k["pairs"],
                           folder=folder, test=k["test"]))
    pairs, folder = models[0]["pairs"], models[0]["folder"]
    train_end, (lo, hi), _ = cache.layout(data, models[0]["test"], args.small)
    if args.limit:
        hi = lo + args.limit
    piece = int(args.piece * cache.MB)
    cuts = list(range(0, train_end - piece + 1, piece))[::-1][:args.pieces]
    begins = cache.doc_starts(data[:train_end])

    valid_t = cache.Text(data[lo:hi])
    feats = second114.split_features(folder, "valid", pairs)
    if args.limit:
        feats = head(feats, args.limit)
    lesson = second114.Lesson(valid_t, feats)
    vx = valid_t.x
    qpos = np.flatnonzero(valid_t.prev == SPACE)
    first = np.concatenate([[False], ~WORD[vx[:-1]]]) & WORD[vx]
    log("knn117: %d bytes of valid, %d anchors; %.1f %% of the first bytes of words follow a space" % (
        len(vx), len(qpos), 100 * (first & (valid_t.prev == SPACE)).sum() / first.sum()))
    for m in models:
        ll, m["h_valid"] = valid_pass(m["model"], m["grab"], lesson, qpos)
        m["p_cell"] = np.exp(ll)
        log("  %s: cell %.4f bits on valid (%.0f s)" % (m["name"], -ll.mean() / math.log(2), time.time() - t0))
    del lesson, feats

    results = {}
    for i, at in enumerate(cuts, 1):
        t1 = time.time()
        view = cache.View(data, begins, at, piece, train_end)
        pf = second114.features(view, pairs, folder)
        plesson = second114.Lesson(view, pf)
        anchors = np.flatnonzero(view.prev == SPACE)
        values = values_of(view.x, anchors)
        t2 = time.time()
        for m in models:
            h = train_pass(m["model"], m["grab"], plesson, anchors)
            if "pca" not in m:
                m["pca"] = Pca(h, args.dim)
                m["search"] = Search(m["pca"](m["h_valid"]), args.k)
                log("  %s: PCA to %d keeps %.1f %% of the variance" % (m["name"], args.dim, 100 * m["pca"].kept))
            keys = m["pca"](h)
            del h
            m["search"].add(keys, values)
            del keys
        del plesson, pf, view
        log("piece %d of %d: %d..%d MB, %d anchors; features %.0f s, reading and search %.0f s (%.0f s in all)" % (
            i, len(cuts), at // cache.MB, (at + piece) // cache.MB, len(anchors), t2 - t1, time.time() - t2,
            time.time() - t0))
        if i in args.report or i == len(cuts):
            tag = "%gMB" % (i * piece / cache.MB)
            for m in models:
                results[m["name"]] = evaluate(m["name"], m["search"], vx, qpos, m["p_cell"], first, tag)
    g = float(np.mean([r["knn"] for r in results.values()]))
    c = float(np.mean([r["control"] for r in results.values()]))
    log("KNN mean of the seeds: search %.2f %%, control %.2f %%: %s" % (
        100 * g, 100 * c, "build the search into the cell" if g >= 0.01 and g - c >= 0.005 else "leave"))


if __name__ == "__main__":
    main()
