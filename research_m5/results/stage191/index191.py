"""Stage 191: the library as an index.  The tables of the library (stage134/build134.py, stage133/library133.py,
stage153/tables153.py) are counted for the contexts a text asks for by a pass over the whole library, at every new
text.  Here the library is sorted once, and a new text is answered from the sorted library without reading it.

A context of k bytes at a place is the k bytes before it; the bytes before the start of the document count as
nothing (lm113.contexts).  For every place of a piece of the library the 32 bytes before it are written nearest
first, a zero byte for every byte before the start of the document, and the places are sorted by these 32 bytes.
The places with the same context of 8, 12, 16, 24 or 32 bytes then stand together, and the bytes that follow them
are a run of one array.  A text asks: where is the run of this context (a search by halving, one order inside the
run of the shorter one), and how many times each byte stands in the run (counted blocks, the two ends by hand).

    build   the index of the pieces of the library (the pieces of build134.py: enwik9 from 100 MB, 45 MB each, cut at
            the starts of pages): for a piece the sorted places (uint32), the bytes that follow them, the counts of
            the bytes in the blocks before each block, the starts of the documents and where the runs of the first
            two bytes begin
    tables  the tables of the texts in the files and the folder build134.save writes (so the programs that read the
            tables read these), for the contexts that the valid part and the test part of the texts ask for, as
            tables153.py takes them

    python index191.py build --enwik9 enwik9 --out index [--mb 90] [--jobs 4]
    python index191.py tables --index index --enwik9 enwik9 --enwik8 enwik8 --also own8 --out tables [--mb 90]
"""
import argparse
import hashlib
import json
import multiprocessing
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage133"))
import library133  # noqa: E402
from library133 import build134  # noqa: E402

cache, lm = build134.cache, build134.lm
MB = 10 ** 6
B = 4096  # the bytes that follow are counted in blocks of so many
U8, U48 = np.uint64(8), np.uint64(48)
FULL, HALF = np.uint64(0xFFFFFFFFFFFFFFFF), np.uint64(0xFFFFFFFF00000000)
ORDERS = (8, 12, 16, 24, 32)
# an order: the key that ends it (bytes 1-8, 9-16, 17-24, 25-32 before the place) and how much of the key it takes
CHAIN = {8: (0, FULL), 12: (1, HALF), 16: (1, FULL), 24: (2, FULL), 32: (3, FULL)}
START, END = 100 * MB, 1000 * MB  # the library: enwik9 beyond its first 100 MB


def distances(t):
    """How far every place of a text stands from the start of its document."""
    ends = np.concatenate([t.begins[1:], [t.n]])
    return np.arange(t.n, dtype=np.int64) - np.repeat(t.begins, ends - t.begins)


def keys_all(x, dist):
    """The four keys of every place: the bytes 1..8, 9..16, 17..24, 25..32 before it, the nearest in the highest
    byte of a key; a byte before the start of the document is a zero."""
    out = []
    for j in range(4):
        key = np.zeros(len(x), dtype=np.uint64)
        for i in range(8 * j + 1, 8 * j + 9):
            s = np.zeros(len(x), dtype=np.uint64)
            s[i:] = np.where(dist[i:] >= i, x[:-i], 0)
            key = (key << U8) | s
        out.append(key)
    return out


def key_at(x, dist, pos, j):
    """keys_all(...)[j] at the places pos (dist: how far each of them stands from the start of its document)."""
    key = np.zeros(len(pos), dtype=np.uint64)
    for i in range(8 * j + 1, 8 * j + 9):
        s = np.where(dist >= i, x[np.maximum(pos - i, 0)], 0).astype(np.uint64)
        key = (key << U8) | s
    return key


def name_of(folder, i, what):
    return os.path.join(folder, "piece-%02d.%s" % (i, what))


def build_piece(job):
    path, folder, i, offset, size = job
    t0 = time.time()
    if os.path.exists(name_of(folder, i, "json")):
        return i, size, 0.0
    with open(path, "rb") as fh:
        fh.seek(offset)
        raw = fh.read(size)
    assert len(raw) == size
    t = cache.Text(raw)
    x, begins, n, dist = t.x, t.begins, t.n, distances(t)
    del t, raw
    assert not (x == 0).any(), "a zero byte in the library: here it stands for a byte before a document"
    keys = keys_all(x, dist)
    del dist
    order = np.lexsort((keys[3], keys[2], keys[1], keys[0]))
    top = np.searchsorted(keys[0][order] >> U48, np.arange(65537, dtype=np.uint64))
    del keys
    f = x[order]
    nb = n // B
    at = (np.arange(nb, dtype=np.int64)[:, None] * 256 + f[:nb * B].reshape(nb, B)).ravel()
    hist = np.bincount(at, minlength=nb * 256).reshape(nb, 256)
    del at
    cum = np.concatenate([np.zeros((1, 256), dtype=np.int64), np.cumsum(hist, 0)]).astype(np.uint32)
    np.save(name_of(folder, i, "pa.npy"), order.astype(np.uint32))
    np.save(name_of(folder, i, "f.npy"), f)
    np.save(name_of(folder, i, "cum.npy"), cum)
    np.save(name_of(folder, i, "begins.npy"), begins.astype(np.int64))
    np.save(name_of(folder, i, "top.npy"), top.astype(np.int64))
    with open(name_of(folder, i, "json.new"), "w") as fh:
        json.dump(dict(offset=offset, bytes=size, block=B, sha256=hashlib.sha256(x.tobytes()).hexdigest()), fh)
    os.replace(name_of(folder, i, "json.new"), name_of(folder, i, "json"))
    return i, size, time.time() - t0


def cuts_of(path, mb):
    """Where the pieces of the library begin and how long they are; with mb the pieces library133.py reads for
    --sizes mb --last mb (it stops when it has read mb MB less 5)."""
    out, pos = [], START
    for raw in build134.pieces(path, START, END):
        out.append((pos, len(raw)))
        pos += len(raw)
        if mb and pos - START >= mb * MB - build134.NEAR:
            break
    return out


def build(args):
    global START, END
    t0 = time.time()
    if args.small:  # a small check: another stretch of enwik9 in other pieces
        START, END, build134.CHUNK = (int(v * MB) for v in args.small)
    os.makedirs(args.out, exist_ok=True)
    jobs = [(args.enwik9, args.out, i, a, n) for i, (a, n) in enumerate(cuts_of(args.enwik9, args.mb))]
    lm.log("index191 build: %d pieces of the library, %d bytes (%.0f s)" % (
        len(jobs), sum(j[4] for j in jobs), time.time() - t0))
    if args.jobs > 1:
        with multiprocessing.get_context("fork").Pool(args.jobs, maxtasksperchild=1) as pool:
            done = pool.imap_unordered(build_piece, jobs)
            for i, size, took in done:
                lm.log("  piece %d: %d bytes sorted (%.0f s; %.0f s in all)" % (i, size, took, time.time() - t0))
    else:
        for job in jobs:
            i, size, took = build_piece(job)
            lm.log("  piece %d: %d bytes sorted (%.0f s; %.0f s in all)" % (i, size, took, time.time() - t0))
    with open(os.path.join(args.out, "pieces.json"), "w") as fh:
        json.dump(dict(pieces=len(jobs), bytes=sum(j[4] for j in jobs)), fh)
    lm.log("index191 build done: %d pieces, %d bytes of the library (%.0f s)" % (
        len(jobs), sum(j[4] for j in jobs), time.time() - t0))


class Piece:
    """A piece of the library with its index."""

    def __init__(self, path, folder, i):
        meta = json.load(open(name_of(folder, i, "json")))
        assert meta["block"] == B
        with open(path, "rb") as fh:
            fh.seek(meta["offset"])
            raw = fh.read(meta["bytes"])
        assert hashlib.sha256(raw).hexdigest() == meta["sha256"], "piece %d is not the text the index was made of" % i
        self.x = np.frombuffer(raw, dtype=np.uint8)
        self.n = len(self.x)
        self.pa = np.load(name_of(folder, i, "pa.npy"))
        self.f = np.load(name_of(folder, i, "f.npy"))
        self.cum = np.load(name_of(folder, i, "cum.npy"), mmap_mode="r")
        self.begins = np.load(name_of(folder, i, "begins.npy"))
        self.top = np.load(name_of(folder, i, "top.npy"))

    def key(self, rows, j, mask):
        pos = self.pa[rows].astype(np.int64)
        dist = pos - self.begins[np.searchsorted(self.begins, pos, side="right") - 1]
        return key_at(self.x, dist, pos, j) & mask

    def bound(self, lo, hi, target, j, mask, right):
        """In the rows lo..hi (the keys j of them go up): the first row whose key is not under the target, or with
        right the first whose key is over it."""
        lo, hi = lo.copy(), hi.copy()
        act = np.flatnonzero(lo < hi)
        while len(act):
            mid = (lo[act] + hi[act]) // 2
            v = self.key(mid, j, mask)
            go = (v <= target[act]) if right else (v < target[act])
            lo[act] = np.where(go, mid + 1, lo[act])
            hi[act] = np.where(go, hi[act], mid)
            act = act[lo[act] < hi[act]]
        return lo

    def followers(self, lo, hi):
        """For the runs lo..hi: (the number of the run * 256 + the byte, how many times the byte stands in it)."""
        length = hi - lo
        some = np.flatnonzero(length > 0)
        big = some[length[some] >= 2 * B]
        small = some[length[some] < 2 * B]
        seg = [(small, lo[small], length[small])]
        keys, counts = [], []
        if len(big):
            a, b = -(-lo[big] // B), hi[big] // B
            dense = self.cum[b].astype(np.int64) - self.cum[a].astype(np.int64)
            r, byte = np.nonzero(dense)
            keys.append(big[r] * 256 + byte)
            counts.append(dense[r, byte])
            seg += [(big, lo[big], a * B - lo[big]), (big, b * B, hi[big] - b * B)]
        run, at, m = (np.concatenate([s[i] for s in seg]) for i in range(3))
        ok = m > 0
        run, at, m = run[ok], at[ok], m[ok]
        ends = np.cumsum(m)
        s = 0
        while s < len(m):  # at most 16 million bytes at a time
            e = max(int(np.searchsorted(ends, (ends[s - 1] if s else 0) + (1 << 24), side="right")), s + 1)
            mm = m[s:e]
            first = np.cumsum(mm) - mm
            rows = np.repeat(at[s:e] - first, mm) + np.arange(int(mm.sum()), dtype=np.int64)
            u, c = np.unique(np.repeat(run[s:e], mm) * 256 + self.f[rows], return_counts=True)
            keys.append(u)
            counts.append(c)
            s = e
        return merge(keys, counts)


def merge(keys, counts):
    if not keys:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    keys, counts = np.concatenate(keys).astype(np.int64), np.concatenate(counts).astype(np.int64)
    order = np.argsort(keys, kind="stable")
    keys, counts = keys[order], counts[order]
    new = np.ones(len(keys), dtype=bool)
    new[1:] = keys[1:] != keys[:-1]
    first = np.flatnonzero(new)
    return keys[first], (np.add.reduceat(counts, first) if len(first) else counts[:0])


class Asked:
    """What the parts of the texts ask for: for every order the contexts (sorted hashes, as the tables keep them), the
    four keys of a place where each stands, and the number of its context of the order before."""

    def __init__(self, parts):
        hashes = {k: np.concatenate([lm.context_of(t, k) >> U8 for t in parts]) for k in ORDERS}
        offsets = np.concatenate([[0], np.cumsum([t.n for t in parts])])
        dists = [distances(t) for t in parts]
        self.hash, self.keys, self.parent = {}, {}, {}
        before = None
        for k in ORDERS:
            u, first = np.unique(hashes[k], return_index=True)
            no = np.searchsorted(offsets, first, side="right") - 1
            place = first - offsets[no]
            keys = np.zeros((len(u), 4), dtype=np.uint64)
            for i, t in enumerate(parts):
                assert not (t.x == 0).any(), "a zero byte in a text: here it stands for a byte before a document"
                sel = np.flatnonzero(no == i)
                dist = dists[i][place[sel]]
                for j in range(4):
                    keys[sel, j] = key_at(t.x, dist, place[sel], j)
            self.hash[k], self.keys[k] = u, keys
            if before is not None:
                self.parent[k] = np.searchsorted(self.hash[before], hashes[before][first])
                assert np.array_equal(self.hash[before][self.parent[k]], hashes[before][first])
            before = k

    def look(self, piece):
        """order -> (run * 256 + byte, count) of a piece of the library."""
        out, lo, hi = {}, None, None
        for k in ORDERS:
            j, mask = CHAIN[k]
            target = self.keys[k][:, j] & mask
            if k == ORDERS[0]:
                bucket = (target >> U48).astype(np.int64)
                lo, hi = piece.top[bucket], piece.top[bucket + 1]
            else:
                lo, hi = lo[self.parent[k]], hi[self.parent[k]]
            lo = piece.bound(lo, hi, target, j, mask, False)
            hi = piece.bound(lo, hi, target, j, mask, True)
            out[k] = piece.followers(lo, hi)
        return out


ASKED, WHERE = None, None


def look_piece(i):
    t0 = time.time()
    piece = Piece(WHERE[0], WHERE[1], i)
    return i, piece.n, ASKED.look(piece), time.time() - t0


def tables_of(parts, path, folder, pieces, jobs=1):
    """order -> (the keys of the table, their counts) for the contexts of the parts, from the first pieces of the
    index; and the bytes of the library that stand behind them."""
    global ASKED, WHERE
    ASKED, WHERE = Asked(parts), (path, folder)
    got = {k: ([], []) for k in ORDERS}
    read = 0
    if jobs > 1:
        with multiprocessing.get_context("fork").Pool(jobs, maxtasksperchild=4) as pool:
            results = list(pool.imap(look_piece, range(pieces)))
    else:
        results = map(look_piece, range(pieces))
    for i, n, found, took in results:
        read += n
        for k in ORDERS:
            got[k][0].append(found[k][0])
            got[k][1].append(found[k][1])
        lm.log("  piece %d of the index answered (%.1f s)" % (i, took))
    out = {}
    for k in ORDERS:
        keys, counts = merge(*got[k])
        pair = (ASKED.hash[k][keys >> 8] << U8) | (keys & 255).astype(np.uint64)
        out[k] = (pair, counts)
    return out, read, ASKED


def parts_of(paths):
    """The valid part and the test part of every text, as tables153.py takes them."""
    out = []
    for path in paths:
        with open(path, "rb") as fh:
            data = fh.read()
        _, valid, test = cache.layout(data, "standard")
        out += [cache.Text(data[a:b]) for a, b in (valid, test)]
    return out


def tables(args):
    t0 = time.time()
    cuts = cuts_of_index(args.index, args.mb)
    parts = parts_of([args.enwik8] + list(args.also))
    found, read, asked = tables_of(parts, args.enwik9, args.index, cuts, args.jobs)
    lm.log("index191 tables: %d pieces of the index answer %s (%.0f s)" % (
        cuts, ", ".join("%d contexts of %d bytes" % (len(asked.hash[k]), k) for k in args.orders), time.time() - t0))
    kept = {k: [found[k][0], found[k][1], []] for k in args.orders}
    build134.save(args.out, read, kept, {k: asked.hash[k] for k in args.orders}, t0)
    lm.log("index191 tables done (%.0f s)" % (time.time() - t0))


def cuts_of_index(folder, mb):
    """How many pieces of the index stand for mb MB of the library (0: all of them)."""
    n = json.load(open(os.path.join(folder, "pieces.json")))["pieces"]
    if not mb:
        return n
    read = 0
    for i in range(n):
        read += json.load(open(name_of(folder, i, "json")))["bytes"]
        if read >= mb * MB - build134.NEAR:
            return i + 1
    raise SystemExit("the index holds %d bytes of the library, %d MB are asked" % (read, mb))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    b = sub.add_parser("build")
    b.add_argument("--enwik9", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--mb", type=int, default=0, help="only the first MB of the library (0: all 900)")
    b.add_argument("--jobs", type=int, default=1)
    b.add_argument("--small", type=float, nargs=3, metavar=("FROM", "TO", "PIECE"),
                   help="a small check: the library is enwik9 from FROM to TO MB in pieces of PIECE MB")
    t = sub.add_parser("tables")
    t.add_argument("--index", required=True)
    t.add_argument("--enwik9", required=True)
    t.add_argument("--enwik8", required=True)
    t.add_argument("--also", nargs="*", default=[])
    t.add_argument("--out", required=True)
    t.add_argument("--mb", type=int, default=0, help="the first MB of the library, as --sizes MB --last MB (0: all)")
    t.add_argument("--orders", type=int, nargs="+", default=list(ORDERS))
    t.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args()
    dict(build=build, tables=tables)[args.what](args)


if __name__ == "__main__":
    main()
