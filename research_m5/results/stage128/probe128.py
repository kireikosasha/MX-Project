"""Stage 128, a probe before any network: what more can the encyclopedia say than its contexts of 8 to 32 bytes?

The cell of stage 123 reads the foreign text (900 MB of enwik9 beyond enwik8) through five byte contexts: the last 8,
12, 16, 24 and 32 bytes.  Its memory of its own 90 MB has more kinds of context: the bytes from 1 to 16 and two contexts
of words ("w1": the word written so far, ASCII case folded, with the whole word before it and the byte just before the
word; "w2": the same with the two whole words before it; lm113.word_contexts).  Two such kinds are counted here over
the foreign text, each as a small memory blended as in PPM (stage 115) and mixed with a kept cell as in stages 115,
121, 122 and 126: p = (1 - lambda) p_cell + lambda p_mem, lambda for each bucket (the highest level whose context was
seen) chosen on the first half of valid, judged on the second half.

  * words: the contexts w1 and w2 (a context of words is the same whatever the case of the words and whatever stood
    between the words before the last byte, so "[[United States]] of" and "united states of" meet);
  * short: the last 4, 5 and 6 bytes (the cell has them only over its own 90 MB, ten times less text).

Control for each kind: the same memory counted over the cell's own 90 MB, which the cell already has (what any further
counted memory gives).  Cells: those of stage 123 with the encyclopedia (dm-256, two seeds) and, for reference, those
of stage 116 without it.  Only the contexts that valid asks for are counted.  The rule is in README (stage 128).

    python probe128.py --enwik8 PATH/enwik8 --enwik9 PATH/enwik9 --bytes A.keep B.keep --foreign C.keep D.keep \
        --mask ../stage123/data/valid-copies.npy
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
for stage in ("stage123", "stage116", "stage115", "stage114"):
    sys.path.insert(0, os.path.join(HERE, "..", stage))
import cache114 as cache  # noqa: E402
import foreign123  # noqa: E402
import probe115  # noqa: E402
import probe115w  # noqa: E402
import slow116  # noqa: E402
from cache114 import lm  # noqa: E402

U = np.uint64
MB = 10 ** 6
KINDS = {"words": ("w1", "w2"), "short": (4, 5, 6)}
OVER = 4096
CHUNK = 45 * MB
FLOOR = 0.003   # the share of bits the foreign memory must take over the cell with the encyclopedia
CONTROL = 0.0005
log = probe115w.log


def hashes(x, k):
    """The context k at every place of the bytes x (np.uint8), without its last 8 bits (room for the byte)."""
    if isinstance(k, str):
        h = lm.context_of(cache.Text(x.tobytes()), k)
    else:
        h = probe115.hash_of(x, k)
    return h >> U(8)


class Memory:
    """Counts of (context, byte) for the contexts asked for by valid, one table per level."""

    def __init__(self, levels, asked):
        self.levels_, self.asked = levels, asked
        self.keys = {k: np.zeros(0, U) for k in levels}
        self.counts = {k: np.zeros(0, np.int64) for k in levels}
        self.bytes = 0

    def add(self, c, ov):
        """Count the bytes c[ov:], their contexts reaching back into c[:ov]."""
        f = c[ov:].astype(U)
        for k in self.levels_:
            h = hashes(c, k)[ov:]
            q = self.asked[k]
            at = np.searchsorted(q, h).clip(0, len(q) - 1)
            m = q[at] == h
            del at
            with np.errstate(over="ignore"):
                comb = (h[m] << U(8)) | f[m]
            del h, m
            u, n = np.unique(comb, return_counts=True)
            del comb
            keys = np.concatenate([self.keys[k], u])
            counts = np.concatenate([self.counts[k], n])
            u, inv = np.unique(keys, return_inverse=True)
            self.keys[k] = u
            self.counts[k] = np.bincount(inv, weights=counts, minlength=len(u)).astype(np.int64)
        self.bytes += len(c) - ov

    def levels(self, queries, vx):
        """(count of the byte, total, distinct) of each valid place for each level, from low to high."""
        out = []
        for k in self.levels_:
            run, count = self.keys[k], self.counts[k]
            if len(run) == 0:
                z = np.zeros(len(vx), np.int64)
                out.append((z, z, z))
                continue
            ctx = run >> U(8)
            cedge = np.concatenate([[0], np.flatnonzero(np.diff(ctx)) + 1])
            total = np.add.reduceat(count, cedge)
            distinct = np.diff(np.concatenate([cedge, [len(ctx)]]))
            ckeys = ctx[cedge]
            with np.errstate(over="ignore"):
                q = (queries[k] << U(8)) | vx.astype(U)
            at = np.searchsorted(run, q).clip(0, len(run) - 1)
            c = np.where(run[at] == q, count[at], 0)
            at = np.searchsorted(ckeys, queries[k]).clip(0, len(ckeys) - 1)
            seen = ckeys[at] == queries[k]
            out.append((c, np.where(seen, total[at], 0), np.where(seen, distinct[at], 0)))
        return out


def read(path, a, b):
    with open(path, "rb") as fh:
        fh.seek(a)
        return np.frombuffer(fh.read(b - a), np.uint8)


def cells_of(args, data, lo, hi):
    """Probability of the true byte at each place of valid for each kept cell (name, kind, p); as search126.py."""
    cells = []
    for kind, paths in (("bytes", args.bytes), ("foreign", args.foreign)):
        for path in paths:
            k = torch.load(path, weights_only=False)
            closers = [p[1] for p in k["pairs"]]
            text = cache.Text(data[lo:hi])
            if kind == "bytes":
                model = slow116.Reader(k["hidden"], closers=closers, experts=lm.EXPERTS, signals=lm.SIGNALS,
                                       slow=k["slow"], size=k["size"])
                feats = slow116.split_features(os.path.join(HERE, "..", "stage116", k["cache"]), "valid", k["pairs"])
                lesson = slow116.Lesson(text, feats)
            else:
                model = foreign123.Reader(k["hidden"], closers=closers, experts=foreign123.EXPERTS,
                                          signals=foreign123.SIGNALS, size=k["size"], depth=k["depth"])
                s123 = os.path.join(HERE, "..", "stage123")
                memory = foreign123.Foreign(os.path.join(s123, k["foreign"]))
                feats = foreign123.split_features(os.path.join(s123, k["cache"]), "valid", k["pairs"], memory, text)
                lesson = foreign123.Lesson(text, feats)
            model.load_state_dict(k["model"])
            model.eval()
            evaluate = slow116.evaluate_stream if kind == "bytes" else foreign123.evaluate_stream
            with torch.no_grad():
                r = evaluate(model, lesson, True)
            cells.append((os.path.basename(path), kind, torch.exp(r["ll"]).double().numpy()))
            log("  cell %s (%s): %.4f bits on valid" % (cells[-1][0], kind, r["bits"]))
            del model, lesson, feats
    return cells


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enwik8", required=True)
    ap.add_argument("--enwik9", required=True)
    ap.add_argument("--bytes", nargs="*", default=[])
    ap.add_argument("--foreign", nargs="*", default=[])
    ap.add_argument("--mask", required=True, help="the places of valid in long copies (mask123.py)")
    ap.add_argument("--own-mb", type=int, default=0, help="only the first MB of the own text (a check)")
    ap.add_argument("--foreign-mb", type=int, default=900)
    ap.add_argument("--check", type=int, default=0, help="a check of the program: the first N bytes of valid, "
                    "a cell that gives 0.3 to every true byte")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    t0 = time.time()
    data = open(args.enwik8, "rb").read()
    train_end, (lo, hi), _ = cache.layout(data, "standard")
    assert read(args.enwik9, 0, 1000).tobytes() == data[:1000]
    mask = np.load(args.mask)
    assert len(mask) == hi - lo, "the mask is not of valid"
    if args.check:
        hi = lo + args.check
        mask = mask[:args.check]
        cells = [("check", "bytes", np.full(hi - lo, 0.3))]
    else:
        cells = cells_of(args, data, lo, hi)
    x = np.frombuffer(data, np.uint8)
    vx = x[lo:hi]
    n = hi - lo
    half = n // 2
    queries, asked = {}, {}
    for kind, levels in KINDS.items():
        for k in levels:
            queries[k] = hashes(x[lo - OVER:hi], k)[OVER:]
            asked[k] = np.unique(queries[k])
    log("probe128: valid %d bytes; contexts asked for: %s (%.0f s)" % (
        n, " ".join("%s:%d" % (k, len(a)) for k, a in asked.items()), time.time() - t0))

    results = {}
    own_end = train_end if not args.own_mb else min(train_end, args.own_mb * MB)
    for kind, levels in KINDS.items():
        for library in ("own", "foreign"):
            mem = Memory(levels, asked)
            if library == "own":
                for a in range(0, own_end, CHUNK):
                    b = min(a + CHUNK, own_end)
                    a0 = max(a - OVER, 0)
                    mem.add(x[a0:b], a - a0)
            else:
                start = 100 * MB
                for a in range(start, start + args.foreign_mb * MB, CHUNK):
                    b = min(a + CHUNK, start + args.foreign_mb * MB)
                    mem.add(read(args.enwik9, a - OVER, b), OVER)
            lv = mem.levels(queries, vx)
            del mem
            p_mem, top = probe115w.blend(lv)
            seen = " ".join("%s:%.3f" % (k, (v[1] > 0).mean()) for k, v in zip(levels, lv))
            log("  %s %s: contexts of valid seen %s (%.0f s)" % (kind, library, seen, time.time() - t0))
            for cname, ckind, p_cell in cells:
                before, after, chosen, mixed = probe115w.judge(p_cell, p_mem, top, half)
                sh = np.arange(n) >= half
                clean = sh & ~mask
                b0, b1 = -np.log2(p_cell[clean]).sum(), -np.log2(mixed[clean]).sum()
                gain, gain_clean = 1 - after / before, 1 - b1 / b0
                results.setdefault((kind, library, ckind), []).append((gain, gain_clean))
                log("PROBE128 %-5s %-7s cell %s (%s) second half: %.4f -> %.4f: %.2f %% fewer bits, without the long "
                    "copies %.2f %%; lambda %s" % (kind, library, cname, ckind, before, after, 100 * gain,
                                                    100 * gain_clean,
                                                    " ".join("%d:%g" % kv for kv in sorted(chosen.items()))))
    log("PROBE128 means of the seeds:")
    means = {}
    for key, gs in sorted(results.items()):
        means[key] = tuple(float(np.mean([g[i] for g in gs])) for i in (0, 1))
        log("  %-5s %-7s %-7s %.2f %% (without the long copies %.2f %%)" % (key + tuple(100 * v for v in means[key])))
    for letter, kind in (("A", "words"), ("B", "short")):
        got = means.get((kind, "foreign", "foreign"))
        ctl = means.get((kind, "own", "foreign"))
        if got is None:
            continue
        verdict = "build into the cell" if got[0] >= FLOOR and ctl[0] <= CONTROL else "leave"
        log("PROBE128 %s. %s over the cell with the encyclopedia: foreign %.2f %%, own (control) %.2f %% -> %s%s" % (
            letter, kind, 100 * got[0], 100 * ctl[0], verdict,
            "; caveat: without the long copies %.2f %%, less than half" % (100 * got[1])
            if verdict != "leave" and got[1] < got[0] / 2 else ""))
    log("probe128 done (%.0f s)" % (time.time() - t0))


if __name__ == "__main__":
    main()
