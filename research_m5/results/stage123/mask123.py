"""Stage 123: the places of valid that stand in long verbatim copies in the foreign text (as copies122.py marks them).

A place of valid is "foreign only" if its context of 64 bytes was seen in the foreign text (enwik9 beyond its first
100 MB) and not in the cell's own training text (enwik8, 0..90 MB); a run of at least 256 consecutive foreign-only
places is a long copy.  The mask (one bool for every byte of valid) is saved, so that the bits of a cell on valid can be
read with and without the long copies.

    python mask123.py --enwik8 PATH/enwik8 --enwik9 PATH/enwik9 --out data/valid-copies.npy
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
    ap.add_argument("--out", required=True)
    ap.add_argument("--foreign", type=int, default=900)
    args = ap.parse_args()
    t0 = time.time()
    data = open(args.enwik8, "rb").read()
    train_end, (lo, hi), _ = cache.layout(data, "standard")
    x = np.frombuffer(data[:hi], np.uint8)
    vx = x[lo:hi]
    q = {64: probe115.hash_of(x[lo - 160:hi], 64)[160:] >> U(8)}
    asked = {64: np.unique(q[64])}
    own = probe122.Memory(asked)
    for a in range(0, train_end, probe122.CHUNK):
        b = min(a + probe122.CHUNK, train_end)
        a0 = max(a - 160, 0)
        own.add(x[a0:b], a - a0)
    seen_own = own.levels(q, vx)[0][1] > 0
    del own
    foreign = probe122.Memory(asked)
    for a in range(100 * MB, (100 + args.foreign) * MB, probe122.CHUNK):
        b = min(a + probe122.CHUNK, (100 + args.foreign) * MB)
        foreign.add(probe122.read(args.enwik9, a - 160, b), 160)
    seen_f = foreign.levels(q, vx)[0][1] > 0
    only = seen_f & ~seen_own
    d = np.diff(np.concatenate([[0], only.astype(np.int8), [0]]))
    st, en = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    mask = np.zeros(len(vx), bool)
    for s, e in zip(st, en):
        if e - s >= LONG:
            mask[s:e] = True
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.save(args.out, mask)
    log("mask123: foreign-only places %.2f %% of valid, in long copies %.2f %% (%d runs) (%.0f s)" % (
        100 * only.mean(), 100 * mask.mean(), int(((en - st) >= LONG).sum()), time.time() - t0))


if __name__ == "__main__":
    main()
