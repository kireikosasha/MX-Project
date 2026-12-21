"""Stage 122, a check made after the result of probe122.py: how much of the gain of the foreign memory comes from long
verbatim copies of text, and how much from everything else?

The foreign memory is counted again as in probe122.py (contexts of 4..32 bytes, the same blend and the same lambda),
and also with contexts of 64 and 128 bytes, only to mark places.  A place of valid is "foreign only" if its context of
64 bytes was seen in the foreign text and not in the cell's own training text.  A run of consecutive foreign-only
places of at least 256 bytes is a long copy: a passage of valid that stands, word for word, somewhere in the foreign
text and nowhere in the training text.  The gain of the second half of valid is split between the places inside long
copies and the rest; the longest copies are shown.

    python copies122.py --enwik8 PATH/enwik8 --enwik9 PATH/enwik9 --keep A.keep B.keep
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import probe122  # noqa: E402

probe122.ORDERS = probe122.ORDERS + (64, 128)
from probe122 import MB, U, cache, dyneval115, probe115, probe115w, second114, log  # noqa: E402

BLEND = 6
LONG = 256


def runs(mask):
    """Start and length of each run of True."""
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1)
    return starts, ends - starts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enwik8", required=True)
    ap.add_argument("--enwik9", required=True)
    ap.add_argument("--keep", nargs="+", required=True)
    ap.add_argument("--foreign", type=int, default=900)
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    data = open(args.enwik8, "rb").read()
    t0 = time.time()
    k0 = torch.load(args.keep[0], weights_only=False)
    train_end, (lo, hi), _ = cache.layout(data, k0["test"])
    x = np.frombuffer(data[:hi], np.uint8)
    vx = x[lo:hi]
    n = hi - lo
    half = n // 2
    queries, asked = {}, {}
    for k in probe122.ORDERS:
        queries[k] = probe115.hash_of(x[lo - 160:hi], k)[160:] >> U(8)
        asked[k] = np.unique(queries[k])
    cells = []
    for path in args.keep:
        model, k = dyneval115.load(path)
        lesson = second114.Lesson(cache.Text(data[lo:hi]), second114.split_features(k["cache"], "valid", k["pairs"]))
        p_cell = torch.exp(dyneval115.dynamic(model, lesson, "adam", 0.0)).double().numpy()
        cells.append((os.path.basename(path), p_cell))
        del model, lesson
    log("copies122: cells read (%.0f s)" % (time.time() - t0))
    own = probe122.Memory(asked)
    for a in range(0, train_end, probe122.CHUNK):
        b = min(a + probe122.CHUNK, train_end)
        a0 = max(a - 160, 0)
        own.add(x[a0:b], a - a0)
    lv_own = own.levels(queries, vx)
    del own
    foreign = probe122.Memory(asked)
    for a in range(100 * MB, (100 + args.foreign) * MB, probe122.CHUNK):
        b = min(a + probe122.CHUNK, (100 + args.foreign) * MB)
        foreign.add(probe122.read(args.enwik9, a - 160, b), 160)
    lv_f = foreign.levels(queries, vx)
    del foreign
    log("copies122: memories counted (%.0f s)" % (time.time() - t0))
    for k, lo_, lf in zip(probe122.ORDERS, lv_own, lv_f):
        log("  order %3d: seen in own %.3f, in foreign %.3f, in foreign only %.3f" % (
            k, (lo_[1] > 0).mean(), (lf[1] > 0).mean(), ((lf[1] > 0) & (lo_[1] == 0)).mean()))
    only = (lv_f[BLEND][1] > 0) & (lv_own[BLEND][1] == 0)
    st, ln = runs(only)
    long_mask = np.zeros(n, bool)
    for s, m in zip(st[ln >= LONG], ln[ln >= LONG]):
        long_mask[s:s + m] = True
    log("  foreign-only places (64 bytes): %.2f %% of valid; in runs of %d bytes or more: %.2f %% (%d runs, "
        "longest %d)" % (100 * only.mean(), LONG, 100 * long_mask.mean(), int((ln >= LONG).sum()),
                          int(ln.max()) if len(ln) else 0))
    p_mem, top = probe115w.blend(lv_f[:BLEND])
    sh = np.arange(n) >= half
    for name, p_cell in cells:
        before, after, chosen, mixed = probe115w.judge(p_cell, p_mem, top, half)
        b_cell = -np.log2(p_cell)
        b_mix = -np.log2(mixed)
        parts = []
        for part, m in (("in long copies", long_mask & sh), ("outside them", ~long_mask & sh)):
            parts.append("%s: %.2f %% of the bits of the half, %.2f %% of the half's bits saved there, %.2f %% fewer "
                         "there" % (part, 100 * b_cell[m].sum() / b_cell[sh].sum(),
                                    100 * (b_cell[m].sum() - b_mix[m].sum()) / b_cell[sh].sum(),
                                    100 * (1 - b_mix[m].sum() / b_cell[m].sum())))
        log("COPIES122 %s: %.2f %% fewer bits in all; %s" % (name, 100 * (1 - after / before), "; ".join(parts)))
    order = np.argsort(-ln)[:6]
    for i in order:
        s = int(st[i])
        snippet = vx[s:s + 160].tobytes().decode("utf-8", "replace").replace("\n", "\\n")
        log("  copy at valid+%d, %d bytes: %s" % (s, int(ln[i]), snippet))


if __name__ == "__main__":
    main()
