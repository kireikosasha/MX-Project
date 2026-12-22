"""Stage 133 (the notebook): the foreign memory for a cell that is only read, at several sizes.  The counting is that of
stage134/build134.py (only the contexts that valid and the standard test ask for; the same pieces of text), in two
steps, so that enwik9 is not read twice:

    python library133.py --enwik8 E8 --enwik9 E9 --out TABLES --sizes 90 270
        enwik9 beyond its first 100 MB: the tables at 90 and 270 MB and at the whole 900 MB
    python library133.py --enwik8 E8 --more more-clean.xml --resume TABLES/size-00900 --out TABLES --sizes 1800 2700 4500
        goes on from the tables of 900 MB with the new pages (stage131/clean131.py)

--last N stops as soon as the tables of size N are saved (a quick check).  --orders counts some of the five orders, so
several processes may share the work.
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage134"))
import build134  # noqa: E402
from build134 import MB, NEAR, U8, build131, cache, foreign123, lm  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enwik8", required=True)
    ap.add_argument("--enwik9", default="")
    ap.add_argument("--more", default="")
    ap.add_argument("--resume", default="", help="a folder of tables to go on from (its bytes.txt says how much was read)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sizes", type=int, nargs="*", default=[])
    ap.add_argument("--last", type=int, default=0)
    ap.add_argument("--orders", type=int, nargs="+", default=list(foreign123.ORDERS))
    args = ap.parse_args()
    assert bool(args.enwik9) != bool(args.more), "one text at a time: --enwik9, or --more with --resume"
    assert bool(args.more) == bool(args.resume)
    t0 = time.time()
    data = open(args.enwik8, "rb").read()
    asked = {k: build134.asked_contexts(data, k) for k in args.orders}
    del data
    tables, read = {}, 0
    for k in args.orders:
        if args.resume:
            tables[k] = [np.load(os.path.join(args.resume, "order-%d.pair.npy" % k)),
                         np.load(os.path.join(args.resume, "order-%d.count.npy" % k)).astype(np.int64), []]
        else:
            tables[k] = [np.zeros(0, np.uint64), np.zeros(0, np.int64), []]
    if args.resume:
        read = int(open(os.path.join(args.resume, "bytes.txt")).read())
    sizes = sorted(s * MB for s in args.sizes)
    source = (args.enwik9, 100 * MB, 1000 * MB) if args.enwik9 else (args.more, 0, os.path.getsize(args.more))
    for raw in build134.pieces(*source):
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
            build134.save(args.out, read, tables, asked, t0)
            done = [s for s in sizes if read >= s - NEAR]
            sizes = [s for s in sizes if read < s - NEAR]
            if args.last and args.last * MB in done:
                lm.log("library133 stopped at %d MB (%.0f s)" % (read // MB, time.time() - t0))
                return
    build134.save(args.out, read, tables, asked, t0)
    lm.log("library133 done (%.0f s)" % (time.time() - t0))


if __name__ == "__main__":
    main()
