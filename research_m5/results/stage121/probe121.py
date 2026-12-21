"""Stage 121, a probe before any network: can a counted memory generalize over classes of words, as the reader's
weights do?

Stage 115 showed that a memory of exact words (the last one to three words and the start of the current word) adds
0.07 % to the kept cell: what followed these words in the corpus, the byte memories already know.  What is left on the
first byte of a word is a choice of word after words it never followed.  The old answer is class-based n-grams (Brown
et al., 1992): words that stand in the same places share a class, and counts over classes see contexts that the exact
words never saw.  No weights are taught: the classes and the counts are found in the training text.

Classes.  For every word of the training text, the counts of its left and its right neighbour among the 2000 most
frequent words (and "another word"), log(1 + count), each row of unit length.  A randomized SVD of the rows of the
50 000 most frequent words gives 64 directions; every word seen at least 3 times is that row projected on them, of
unit length.  Spherical k-means on the 50 000 gives C centres; every such word takes the nearest one.  Words seen
fewer than 3 times share the class "rare", words never seen in the training text the class "new".

Memories, counted over the training text like the memory of words of stage 115 and blended the same way (PPM):

  words    (control, as in stage 115)  start | w1 start | w2 w1 start | w3 w2 w1 start
  classes                              start | c1 start | c2 c1 start | c3 c2 c1 start
  mixed                                start | w1 start | c2 w1 start | c3 c2 w1 start

(w1 is the last word, c1 its class, "start" the start of the current word.)  Each memory is mixed with the kept cell
as in stage 115: p = (1 - lambda) p_cell + lambda p_mem, lambda for each bucket (the highest order whose context was
seen) chosen on the first half of valid, judged on the second.  The rule is in README (stage 121).

    python probe121.py --enwik8 PATH/enwik8 --keep A.keep B.keep [--classes 256 2048] [--own 256]

--own N (a check after the first run, see README): the N most frequent words each get a class of their own, as in
class-based models of words, where the first run put all words like "the", "of", "and" into one class.
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "stage115"))
sys.path.insert(0, os.path.join(HERE, "..", "stage114"))
import cache114 as cache  # noqa: E402
import dyneval115  # noqa: E402
import probe115w  # noqa: E402
import second114  # noqa: E402

U = np.uint64
log = probe115w.log
WORDBYTES = np.frombuffer(bytes(range(48, 58)) + bytes(range(65, 91)) + bytes(range(97, 123)) + bytes(range(128, 256)),
                          np.uint8)


def vocabulary(words, train_end):
    """A number for every word of the text (by its hash) and the count of each number in the training text."""
    _, ids = np.unique(words.W, return_inverse=True)
    ntrain = int(np.searchsorted(words.starts, train_end))
    count = np.bincount(ids[:ntrain], minlength=int(ids.max()) + 1)
    return ids, count, ntrain


def classes(ids, count, ntrain, C, top_ctx=2000, top_words=50000, dim=64, min_count=3, seed=0, iters=30, own=0):
    """Class of every word number: 0..C-1, C for rare words, C + 1 for words not in the training text; with own > 0,
    the own most frequent words each get a class of their own, C + 2 ..."""
    V = len(count)
    order = np.argsort(-count, kind="stable")
    rank = np.empty(V, np.int64)
    rank[order] = np.arange(V)
    col = np.minimum(rank, top_ctx)
    ncol = 2 * (top_ctx + 1)
    t = ids[:ntrain].astype(np.int64)
    key = np.concatenate([t[1:] * ncol + col[t[:-1]], t[:-1] * ncol + (top_ctx + 1) + col[t[1:]]])
    del t
    key, n = np.unique(key, return_counts=True)
    rows, cols = key // ncol, key % ncol
    del key
    vals = np.log1p(n).astype(np.float32)
    del n
    norm = np.sqrt(np.bincount(rows, weights=vals.astype(np.float64) ** 2, minlength=V)).astype(np.float32)
    vals /= norm[rows]
    top = min(top_words, int((count >= min_count).sum()))
    sel = rank[rows] < top
    M = np.zeros((top, ncol), np.float32)
    M[rank[rows[sel]], cols[sel]] = vals[sel]
    rng = np.random.default_rng(seed)
    Y = M @ rng.standard_normal((ncol, dim + 16)).astype(np.float32)
    for _ in range(3):
        Y, _ = np.linalg.qr(Y)
        Y = M @ (M.T @ Y)
    Q, _ = np.linalg.qr(Y)
    _, _, vt = np.linalg.svd(Q.T @ M, full_matrices=False)
    Pd = vt[:dim].T.copy()
    del M, Y, Q
    E = np.zeros((V, dim), np.float32)
    for d in range(dim):
        E[:, d] = np.bincount(rows, weights=vals * Pd[cols, d], minlength=V)
    del rows, cols, vals
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
    X = E[order[:top]]
    cent = X[rng.choice(top, C, replace=False)].copy()
    for _ in range(iters):
        a = np.concatenate([np.argmax(X[r:r + 8192] @ cent.T, axis=1) for r in range(0, top, 8192)])
        new = np.zeros_like(cent)
        np.add.at(new, a, X)
        size = np.bincount(a, minlength=C)
        empty = size == 0
        new[empty] = X[rng.choice(top, int(empty.sum()), replace=False)]
        cent = new / (np.linalg.norm(new, axis=1, keepdims=True) + 1e-9)
    cls = np.full(V, C, np.int64)
    ok = np.flatnonzero(count >= min_count)
    cls[ok] = np.concatenate([np.argmax(E[ok[r:r + 8192]] @ cent.T, axis=1) for r in range(0, len(ok), 8192)])
    cls[count == 0] = C + 1
    if own:
        cls[order[:own]] = C + 2 + np.arange(own)
    return cls, top


def keys(words, pos, order, back):
    """Hash of the context of each place: the order, back[b] of the word b back for b = order-1 .. 1, the start."""
    k = words.wi[pos]
    a = words.starts[np.maximum(k, 0)]
    start = probe115w.mix(words.sub(a, pos), (pos - a).astype(U))
    prev = []
    for b in range(order - 1, 0, -1):
        j = k - b
        prev.append(np.where(j >= 0, back[b][np.maximum(j, 0)], U(b)))
    return probe115w.mix(U(order), *prev, start)


def memory(words, x, train_pos, valid_pos, back, t0, name):
    levels = []
    for order in (1, 2, 3, 4):
        key = keys(words, train_pos, order, back)
        q = keys(words, valid_pos, order, back)
        levels.append(probe115w.counted(key, x[train_pos], q, x[valid_pos]))
        del key, q
    p, top = probe115w.blend(levels)
    seen = [(lv[1] > 0).mean() for lv in levels]
    log("  %-12s counted; contexts seen in valid by order: %s (%.0f s)" % (
        name, " ".join("%.3f" % s for s in seen), time.time() - t0))
    return p, top


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enwik8", required=True)
    ap.add_argument("--keep", nargs="+", required=True)
    ap.add_argument("--classes", type=int, nargs="+", default=[256, 2048])
    ap.add_argument("--own", type=int, default=0, help="the N most frequent words each get a class of their own")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    data = open(args.enwik8, "rb").read()
    t0 = time.time()
    k0 = torch.load(args.keep[0], weights_only=False)
    train_end, (lo, hi), _ = cache.layout(data, k0["test"])
    x = np.frombuffer(data[:hi], np.uint8)
    words = probe115w.Words(x)
    pos = np.flatnonzero(words.covered & (words.wi >= 0))
    train_pos = pos[pos < train_end]
    valid_pos = pos[pos >= lo]
    ids, count, ntrain = vocabulary(words, train_end)
    log("probe121: %d covered places in the training text, %d of %d in valid; %d words in the training text, "
        "%d different, %d seen at least 3 times (%.0f s)" % (
            len(train_pos), len(valid_pos), hi - lo, ntrain, int((count > 0).sum()), int((count >= 3).sum()),
            time.time() - t0))
    W = words.W
    memories = {"words": memory(words, x, train_pos, valid_pos, {1: W, 2: W, 3: W}, t0, "words")}
    vw = np.arange(len(words.starts)) >= ntrain
    for C in args.classes:
        cls, top = classes(ids, count, ntrain, C, own=args.own)
        occ = cls[ids].astype(U) + U(16)
        share_new = (cls[ids][vw] == C + 1).mean()
        share_rare = (cls[ids][vw] == C).mean()
        sizes = np.bincount(cls[ids][:ntrain], minlength=C + 2 + args.own)[:C]
        log("  %d classes (and %d words of their own) from the %d most frequent words: in the text after training "
            "%.1f %% of words new, %.1f %% rare; occurrences per class median %d, largest %d (%.0f s)" % (
                C, args.own, top, 100 * share_new, 100 * share_rare, int(np.median(sizes)), int(sizes.max()),
                time.time() - t0))
        memories["classes%d" % C] = memory(words, x, train_pos, valid_pos, {1: occ, 2: occ, 3: occ}, t0,
                                           "classes%d" % C)
        memories["mixed%d" % C] = memory(words, x, train_pos, valid_pos, {1: W, 2: occ, 3: occ}, t0,
                                         "mixed%d" % C)
        del cls, occ
    del words, ids

    n = hi - lo
    half = n // 2
    vx = x[lo:hi]
    place = np.zeros(n, bool)
    place[valid_pos - lo] = True
    first = np.concatenate([[False], ~np.isin(vx[:-1], WORDBYTES)]) & place
    sh = np.arange(n) >= half
    results = {}
    for path in args.keep:
        model, k = dyneval115.load(path)
        lesson = second114.Lesson(cache.Text(data[lo:hi]), second114.split_features(k["cache"], "valid", k["pairs"]))
        p_cell = torch.exp(dyneval115.dynamic(model, lesson, "adam", 0.0)).double().numpy()
        del model, lesson
        name = os.path.basename(path)
        log("  %s: cell %.4f bits on valid (%.0f s)" % (name, -np.log2(p_cell).mean(), time.time() - t0))
        for mem, (p_v, top_v) in memories.items():
            p_mem = np.full(n, 1 / 256)
            top = np.zeros(n, np.int64)
            p_mem[valid_pos - lo] = p_v
            top[valid_pos - lo] = top_v
            before, after, chosen, mixed = probe115w.judge(p_cell, p_mem, top, half)
            gain = 1 - after / before
            results.setdefault(mem, []).append(gain)
            parts = []
            for cls_name, m in (("first byte of a word", first & sh), ("other covered", place & ~first & sh)):
                b0 = -np.log2(p_cell[m]).sum()
                b1 = -np.log2(mixed[m]).sum()
                parts.append("%s %.2f %%" % (cls_name, 100 * (1 - b1 / b0)))
            log("PROBE121 %s %-12s second half: cell %.4f, with the memory %.4f: %.2f %% fewer bits (%s); lambda %s" % (
                name, mem, before, after, 100 * gain, ", ".join(parts),
                " ".join("%d:%g" % kv for kv in sorted(chosen.items()))))
    means = {m: float(np.mean(g)) for m, g in results.items()}
    w = means.pop("words")
    best = max(means, key=means.get)
    g = means[best]
    log("PROBE121 mean of the seeds: words (control) %.2f %%; %s" % (
        100 * w, ", ".join("%s %.2f %%" % (m, 100 * v) for m, v in means.items())))
    log("PROBE121 decision: the best class memory is %s, %.2f %%: %s" % (
        best, 100 * g, "build it into the cell" if g >= 0.01 and g - w >= 0.005 else "leave"))


if __name__ == "__main__":
    main()
