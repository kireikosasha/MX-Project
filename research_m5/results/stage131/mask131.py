"""Stage 131: the places of valid and of the test that stand in long verbatim copies in the bigger foreign text
(mask123.py and mask124.py with the pages of extract131.py added to the foreign text).

A place is "foreign only" if its context of 64 bytes was seen in the foreign text (enwik9 beyond its first 100 MB and
the new pages) and not in the cell's own training text (enwik8, 0..90 MB); a run of at least 256 consecutive
foreign-only places is a long copy.

    python mask131.py --enwik8 PATH/enwik8 --enwik9 PATH/enwik9 --more PATH/more.xml --out data
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage122"))
import probe122  # noqa: E402

probe122.ORDERS = (64,)
from probe122 import MB, U, cache, probe115, log  # noqa: E402

LONG = 256


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enwik8", required=True)
    ap.add_argument("--enwik9", required=True)
    ap.add_argument("--more", required=True)
    ap.add_argument("--out", required=True, help="folder for valid-copies.npy and test-copies.npy")
    ap.add_argument("--foreign", type=int, default=900)
    ap.add_argument("--limit", type=float, default=0, help="read only this many MB of the new text (0: all)")
    args = ap.parse_args()
    t0 = time.time()
    data = open(args.enwik8, "rb").read()
    train_end, valid, test = cache.layout(data, "standard")
    x = np.frombuffer(data[:test[1]], np.uint8)
    splits = {}
    for name, (lo, hi) in (("valid", valid), ("test", test)):
        q = {64: probe115.hash_of(x[lo - 160:hi], 64)[160:] >> U(8)}
        splits[name] = dict(q=q, x=x[lo:hi], asked={64: np.unique(q[64])})
    for s in splits.values():
        own = probe122.Memory(s["asked"])
        for a in range(0, train_end, probe122.CHUNK):
            b = min(a + probe122.CHUNK, train_end)
            a0 = max(a - 160, 0)
            own.add(x[a0:b], a - a0)
        s["own"] = own.levels(s["q"], s["x"])[0][1] > 0
        del own
        s["foreign"] = probe122.Memory(s["asked"])
    for a in range(100 * MB, (100 + args.foreign) * MB, probe122.CHUNK):
        b = min(a + probe122.CHUNK, (100 + args.foreign) * MB)
        c = probe122.read(args.enwik9, a - 160, b)
        for s in splits.values():
            s["foreign"].add(c, 160)
    for name, s in splits.items():
        s["old"] = s["foreign"].levels(s["q"], s["x"])[0][1] > 0
    log("mask131: enwik9 read (%.0f s)" % (time.time() - t0))
    end = os.path.getsize(args.more)
    if args.limit:
        end = min(end, int(args.limit * MB))
    for a in range(0, end, probe122.CHUNK):
        b = min(a + probe122.CHUNK, end)
        a0 = max(a - 160, 0)
        c = probe122.read(args.more, a0, b)
        for s in splits.values():
            s["foreign"].add(c, a - a0)
    os.makedirs(args.out, exist_ok=True)
    for name, s in splits.items():
        seen = s["foreign"].levels(s["q"], s["x"])[0][1] > 0
        for label, f in (("900 MB", s["old"]), ("with the new pages", seen)):
            only = f & ~s["own"]
            d = np.diff(np.concatenate([[0], only.astype(np.int8), [0]]))
            st, en = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
            mask = np.zeros(len(only), bool)
            for i, j in zip(st, en):
                if j - i >= LONG:
                    mask[i:j] = True
            log("mask131 %s, %s: foreign-only places %.2f %%, in long copies %.2f %% (%d runs)" % (
                name, label, 100 * only.mean(), 100 * mask.mean(), int(((en - st) >= LONG).sum())))
        np.save(os.path.join(args.out, "%s-copies.npy" % name), mask)
    log("mask131 done (%.0f s)" % (time.time() - t0))


if __name__ == "__main__":
    main()
