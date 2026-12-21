"""Stage 122, a probe before any network: does a counted memory of text that the reader never saw tell the kept cell
what it does not know?

The text is the next 900 MB of the same Wikipedia dump: enwik9 beyond its first 100 MB (which are enwik8).  Nothing
is taught: the memory is counted, as the corpus memory of the cell is, with contexts of the last 4, 8, 12, 16, 24 and
32 bytes, and blended as in PPM (stage 115).  It is mixed with the kept cell as in stages 115 and 121:
p = (1 - lambda) p_cell + lambda p_mem, lambda for each bucket (the highest order whose context was seen) chosen on
the first half of valid, judged on the second half.  The control is the same memory counted over the cell's own
training text (enwik8, 0..90 MB): what any further counted memory mixed with the cell gives.  The foreign memory is
judged after 90, 270 and 900 MB of foreign text: how the gain grows with the text.  The rule is in README (stage 122).

Only the contexts that occur in valid are counted (a context never asked for is never needed), so the memory of
900 MB fits in a few hundred MB.

    python probe122.py --enwik8 PATH/enwik8 --enwik9 PATH/enwik9 --keep A.keep B.keep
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
import probe115  # noqa: E402
import probe115w  # noqa: E402
import second114  # noqa: E402

U = np.uint64
MB = 10 ** 6
ORDERS = (4, 8, 12, 16, 24, 32)
OVER = 32
CHUNK = 45 * MB
SNAPS = (90, 270, 900)
log = probe115w.log
WORDBYTES = np.frombuffer(bytes(range(48, 58)) + bytes(range(65, 91)) + bytes(range(97, 123)) + bytes(range(128, 256)),
                          np.uint8)


class Memory:
    """Counts of (context, byte) for the contexts asked for by valid, one table per order."""

    def __init__(self, asked):
        self.asked = asked
        self.keys = {k: np.zeros(0, U) for k in ORDERS}
        self.counts = {k: np.zeros(0, np.int64) for k in ORDERS}
        self.bytes = 0

    def add(self, c, ov):
        """Count the bytes c[ov:], their contexts reaching back into c[:ov]."""
        f = c[ov:].astype(U)
        for k in ORDERS:
            h = probe115.hash_of(c, k)[ov:] >> U(8)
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
        """(count of the byte, total, distinct) of each valid place for each order, from low to high."""
        out = []
        for k in ORDERS:
            run, count = self.keys[k], self.counts[k]
            ctx = run >> U(8)
            if len(run) == 0:
                z = np.zeros(len(vx), np.int64)
                out.append((z, z, z))
                continue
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enwik8", required=True)
    ap.add_argument("--enwik9", required=True)
    ap.add_argument("--keep", nargs="+", required=True)
    ap.add_argument("--foreign", type=int, default=900, help="MB of enwik9 beyond its first 100 MB")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    data = open(args.enwik8, "rb").read()
    t0 = time.time()
    k0 = torch.load(args.keep[0], weights_only=False)
    train_end, (lo, hi), _ = cache.layout(data, k0["test"])
    assert read(args.enwik9, 0, 1000).tobytes() == data[:1000]
    x = np.frombuffer(data[:hi], np.uint8)
    vx = x[lo:hi]
    n = hi - lo
    queries, asked = {}, {}
    for k in ORDERS:
        queries[k] = probe115.hash_of(x[lo - 64:hi], k)[64:] >> U(8)
        asked[k] = np.unique(queries[k])
    log("probe122: valid %d bytes; contexts asked for by order: %s (%.0f s)" % (
        n, " ".join("%d:%d" % (k, len(asked[k])) for k in ORDERS), time.time() - t0))

    half = n // 2
    sh = np.arange(n) >= half
    first = np.concatenate([[False], ~np.isin(vx[:-1], WORDBYTES)]) & np.isin(vx, WORDBYTES)
    cells = []
    for path in args.keep:
        model, k = dyneval115.load(path)
        lesson = second114.Lesson(cache.Text(data[lo:hi]), second114.split_features(k["cache"], "valid", k["pairs"]))
        p_cell = torch.exp(dyneval115.dynamic(model, lesson, "adam", 0.0)).double().numpy()
        del model, lesson
        cells.append((os.path.basename(path), p_cell))
        log("  %s: cell %.4f bits on valid (%.0f s)" % (cells[-1][0], -np.log2(p_cell).mean(), time.time() - t0))

    results = {}

    def probe(mem, name):
        levels = mem.levels(queries, vx)
        p_mem, top = probe115w.blend(levels)
        seen = " ".join("%d:%.3f" % (k, (lv[1] > 0).mean()) for k, lv in zip(ORDERS, levels))
        log("  %s (%d MB counted): contexts of valid seen by order %s (%.0f s)" % (
            name, mem.bytes // MB, seen, time.time() - t0))
        for cname, p_cell in cells:
            before, after, chosen, mixed = probe115w.judge(p_cell, p_mem, top, half)
            gain = 1 - after / before
            results.setdefault(name, []).append(gain)
            parts = []
            for part, m in (("first byte of a word", first & sh), ("other", ~first & sh)):
                b0 = -np.log2(p_cell[m]).sum()
                b1 = -np.log2(mixed[m]).sum()
                parts.append("%s %.2f %%" % (part, 100 * (1 - b1 / b0)))
            log("PROBE122 %s %-14s second half: cell %.4f, with the memory %.4f: %.2f %% fewer bits (%s); lambda %s" % (
                cname, name, before, after, 100 * gain, ", ".join(parts),
                " ".join("%d:%g" % kv for kv in sorted(chosen.items()))))

    own = Memory(asked)
    for a in range(0, train_end, CHUNK):
        b = min(a + CHUNK, train_end)
        a0 = max(a - OVER, 0)
        own.add(x[a0:b], a - a0)
    probe(own, "own 90 MB")
    del own

    foreign = Memory(asked)
    start = 100 * MB
    end = start + args.foreign * MB
    snaps = [s for s in SNAPS if s <= args.foreign] or [args.foreign]
    for a in range(start, end, CHUNK):
        b = min(a + CHUNK, end)
        foreign.add(read(args.enwik9, a - OVER, b), OVER)
        if foreign.bytes // MB in snaps:
            probe(foreign, "foreign %d MB" % (foreign.bytes // MB))

    means = {name: float(np.mean(g)) for name, g in results.items()}
    log("PROBE122 means of the seeds: %s" % ", ".join("%s %.2f %%" % (m, 100 * v) for m, v in means.items()))
    big = "foreign %d MB" % snaps[-1]
    g, c = means[big], means["own 90 MB"]
    log("PROBE122 decision: %s %.2f %%, own (control) %.2f %%: %s" % (
        big, 100 * g, 100 * c, "build the foreign memory into the cell" if g >= 0.01 and c <= 0.001 else "leave"))


if __name__ == "__main__":
    main()
