"""Stage 134: the foreign memory at several sizes, for cells that are only read (stage 133: a cell taught with one
library reads with another).  One pass over the foreign text -- enwik9 beyond its first 100 MB, then the new pages of
stage 131 without the pages that repeat enwik8 -- in the same pieces as build123.py and build131.py cut them; at every
size named the tables are saved as they stand (the first piece end at which the text read is within 5 MB of the size,
or beyond it).

Only the contexts that valid and the standard test ask for are counted: a cell that is read asks for nothing else, and
for these contexts the counts are the same as in the tables of stages 123 and 131.  So the tables are small; with
--orders one process counts some of the five orders, and several processes may write into the same folders.

    python build134.py --enwik8 PATH/enwik8 --enwik9 PATH/enwik9 --more PATH/more-clean.xml --out data/tables \
        --sizes 45 90 270 900 1800 2700 4500 --orders 32
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage131"))
sys.path.insert(0, os.path.join(HERE, "..", "stage123"))
sys.path.insert(0, os.path.join(HERE, "..", "stage114"))
import build131  # noqa: E402
import cache114 as cache  # noqa: E402
import foreign123  # noqa: E402
import second114  # noqa: E402
from cache114 import lm  # noqa: E402

MB = 10 ** 6
CHUNK = 45 * MB
NEAR = 5 * MB
U8 = np.uint64(8)
assert build131.CHUNK == CHUNK


def asked_contexts(data, k):
    """The contexts of k bytes that valid and the standard test ask for."""
    _, valid, test = cache.layout(data, "standard")
    parts = []
    for a, b in (valid, test):
        parts.append(np.unique(lm.context_of(cache.Text(data[a:b]), k) >> U8))
    return np.unique(np.concatenate(parts))


def pieces(path, start, end):
    """The text of a file from start to end in the pieces of build123.py and build131.py (cut at the starts of pages)."""
    pos = start
    with open(path, "rb") as fh:
        while pos < end:
            fh.seek(pos)
            raw = fh.read(min(CHUNK, end - pos))
            if pos + len(raw) < end:
                cut = raw.rfind(b"\n  <page>")
                if cut > 0:
                    raw = raw[:cut + 1]
            pos += len(raw)
            yield raw


def save(out, read, tables, asked, t0):
    folder = os.path.join(out, "size-%05d" % round(read / MB))
    os.makedirs(folder, exist_ok=True)
    for k, (keys, counts, pending) in tables.items():
        if pending:
            keys, counts = build131.merge(keys, counts, pending)
            tables[k] = [keys, counts, []]
        mem = cache.Memory(keys, counts.astype(np.uint32))
        mem.save(folder, "order-%d" % k)
        top1, top2 = second114.tops2_of(mem)
        np.save(os.path.join(folder, "order-%d.top1.npy" % k), top1)
        np.save(os.path.join(folder, "order-%d.top2.npy" % k), top2)
        lm.log("build134 %s order %d: %d keys, %d contexts of %d asked" % (
            os.path.basename(folder), k, len(mem.pair), len(mem.context), len(asked[k])))
    with open(os.path.join(folder, "bytes.txt"), "w") as fh:
        fh.write("%d\n" % read)
    lm.log("build134 %s saved: %d bytes of foreign text read (%.0f s)" % (os.path.basename(folder), read,
                                                                          time.time() - t0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enwik8", required=True)
    ap.add_argument("--enwik9", required=True)
    ap.add_argument("--more", required=True, help="the new pages of stage 131, cleaned (clean131.py)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sizes", type=int, nargs="+", required=True, help="MB of foreign text; the whole text is always saved")
    ap.add_argument("--orders", type=int, nargs="+", default=list(foreign123.ORDERS))
    args = ap.parse_args()
    assert set(args.orders) <= set(foreign123.ORDERS)
    t0 = time.time()
    data = open(args.enwik8, "rb").read()
    asked = {k: asked_contexts(data, k) for k in args.orders}
    del data
    lm.log("build134: contexts asked by valid and the test: %s (%.0f s)" % (
        ", ".join("%d of %d bytes" % (len(asked[k]), k) for k in args.orders), time.time() - t0))
    tables = {k: [np.zeros(0, np.uint64), np.zeros(0, np.int64), []] for k in args.orders}
    sizes = sorted(s * MB for s in args.sizes)
    read = 0
    sources = ((args.enwik9, 100 * MB, 1000 * MB), (args.more, 0, os.path.getsize(args.more)))
    for path, start, end in sources:
        for raw in pieces(path, start, end):
            t = cache.Text(raw)
            for k in args.orders:
                z = lm.context_of(t, k)
                ctx = z >> U8
                at = np.searchsorted(asked[k], ctx).clip(0, len(asked[k]) - 1)
                m = asked[k][at] == ctx
                del at, ctx
                u, c = np.unique((z[m] & lm.KEEP) | t.x[m].astype(np.uint64), return_counts=True)
                del z, m
                tables[k][2].append((u, c))
                if len(tables[k][2]) >= 4:
                    keys, counts = build131.merge(tables[k][0], tables[k][1], tables[k][2])
                    tables[k] = [keys, counts, []]
            read += t.n
            del t
            lm.log("  %d MB read (%.0f s)" % (read // MB, time.time() - t0))
            if sizes and read >= sizes[0] - NEAR:
                save(args.out, read, tables, asked, t0)
                while sizes and read >= sizes[0] - NEAR:
                    sizes.pop(0)
    save(args.out, read, tables, asked, t0)
    lm.log("build134 done (%.0f s)" % (time.time() - t0))


if __name__ == "__main__":
    main()
