"""Stage 131: a bigger encyclopedia.  The foreign memory of stage 123 (enwik9 beyond its first 100 MB, 900 MB) with
more text added: the pages that extract131.py took from a later dump.

For one order k the table of stage 123 is taken as it is (its keys and counts), the new text is read in pieces cut at
the starts of pages, and the bytes that follow the contexts enwik8 can ask for are counted and added, exactly as
build123.py counts them.  The table is saved in the same form, so rotate123.py reads it through --foreign.

    python build131.py --enwik8 PATH/enwik8 --more PATH/more.xml --order 32 --base ../stage123/data/cache-foreign \
        --out data/cache-foreign-big
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage123"))
sys.path.insert(0, os.path.join(HERE, "..", "stage114"))
import build123  # noqa: E402
import cache114 as cache  # noqa: E402
import second114  # noqa: E402
from cache114 import lm  # noqa: E402

MB = 10 ** 6
CHUNK = 45 * MB
U8 = np.uint64(8)


def merge(keys, counts, pending):
    """The sorted keys with their counts and the counted pieces, as one sorted table (one stable sort)."""
    keys = np.concatenate([keys] + [u for u, _ in pending])
    counts = np.concatenate([counts] + [c.astype(np.int64) for _, c in pending])
    order = np.argsort(keys, kind="stable")
    keys, counts = keys[order], counts[order]
    del order
    new = np.ones(len(keys), dtype=bool)
    new[1:] = keys[1:] != keys[:-1]
    first = np.flatnonzero(new)
    del new
    return keys[first], np.add.reduceat(counts, first) if len(first) else counts[:0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enwik8", required=True)
    ap.add_argument("--more", required=True, help="the pages of extract131.py")
    ap.add_argument("--order", type=int, required=True)
    ap.add_argument("--base", required=True, help="the foreign memory of stage 123 (build123.py), or '' for none")
    ap.add_argument("--out", required=True)
    ap.add_argument("--test", default="standard")
    ap.add_argument("--limit", type=float, default=0, help="read only this many MB of the new text (0: all)")
    args = ap.parse_args()
    t0 = time.time()
    k = args.order
    os.makedirs(args.out, exist_ok=True)
    data = open(args.enwik8, "rb").read()
    asked = build123.asked_contexts(data, k, args.test)
    del data
    lm.log("build131 order %d: %d contexts asked by enwik8 (%.0f s)" % (k, len(asked), time.time() - t0))
    name = "order-%d" % k
    if args.base:
        keys = np.load(os.path.join(args.base, name + ".pair.npy"))
        counts = np.load(os.path.join(args.base, name + ".count.npy")).astype(np.int64)
    else:
        keys, counts = np.zeros(0, np.uint64), np.zeros(0, np.int64)
    before = len(keys), len(np.unique(keys >> U8)), int(counts.sum())
    lm.log("  the table there is: %d keys, %d contexts, %d places" % before)
    end = os.path.getsize(args.more)
    if args.limit:
        end = min(end, int(args.limit * MB))
    pending, pos, met, read = [], 0, 0, 0
    with open(args.more, "rb") as fh:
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
    if pending:
        keys, counts = merge(keys, counts, pending)
    assert counts.max() < 2 ** 32
    mem = cache.Memory(keys, counts.astype(np.uint32))
    del keys, counts
    mem.save(args.out, name)
    top1, top2 = second114.tops2_of(mem)
    np.save(os.path.join(args.out, name + ".top1.npy"), top1)
    np.save(os.path.join(args.out, name + ".top2.npy"), top2)
    lm.log("build131 order %d: %d keys (%d before), %d contexts (%d before) of %d asked, %d places counted of %d "
           "read (%.0f s)" % (k, len(mem.pair), before[0], len(mem.context), before[1], len(asked), met, read,
                              time.time() - t0))


if __name__ == "__main__":
    main()
