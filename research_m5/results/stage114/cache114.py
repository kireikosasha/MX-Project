"""Stage 114: the memory of the corpus is counted once.

In rotate113.py every epoch counts the memory of all 90 MB of training text
again: three tables of each order, each a sort of 86-90 million keys, about
12 of the 14 minutes of an epoch of dm-256.  But the memory that a training
document looks into is always the same thing: all 90 MB less the half of the
piece it belongs to.  Here the table of all 90 MB is counted once and kept on
disk.  In an epoch only the contexts that one half of the piece meets are
taken from it, and the counts of that half are subtracted from them (a sort
of 4 million keys): the same counts as a table built from all the text but
that half.  The valid and the test text look into the whole table, which
never changes, so their features are also computed once.

The contexts are those of the whole training text: a context does not reach
over the start of a document (a line "  <page>"), and the halves are the
documents of the whole text with even and with odd numbers.  rotate113.py
cut the text at the ends of each piece instead, so the first document of a
piece began cold there; this changes the contexts of a few hundred bytes at
the ends of each piece.

    import cache114 as cache
    folder = cache.build(data, pairs, CACHE)        # once: about 7 GB on disk
    whole = cache.Whole(data); view = whole.view(at, size)
    feats = cache.features(view, pairs, CACHE)      # in each epoch
"""
import json
import os
import shutil
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage113"))
import lm113 as lm  # noqa: E402

MB = 10 ** 6
VERSION = 1
SPLITS = ("valid", "test")
ARRAYS = ("gp", "gn", "gd", "gm", "lp", "ln", "ld", "kind", "depth", "since", "misfits", "gc", "lc")


def doc_starts(x):
    """Where documents begin: at 0 and after every newline that starts a line "  <page>"."""
    starts = [0]
    at = x.find(b"\n  <page>")
    while at >= 0:
        if 0 < at + 1 < len(x) and at + 1 > starts[-1]:
            starts.append(at + 1)
        at = x.find(b"\n  <page>", at + 1)
    return np.array(starts, dtype=np.int64)


class Text:
    """A split made from bytes (as in rotate113.py); first_source numbers its first document."""

    def __init__(self, x, first_source=0):
        begins = doc_starts(x)
        ends = np.concatenate([begins[1:], [len(x)]])
        self.x = np.frombuffer(x, dtype=np.uint8).copy()
        self.n = len(self.x)
        self.starts = np.zeros(self.n, dtype=bool)
        self.starts[begins] = True
        self.doc = np.repeat(np.arange(len(ends), dtype=np.int32), ends - begins)
        source = np.arange(first_source, first_source + len(ends), dtype=np.int64)
        self.half = (source % 2).astype(np.int8)[self.doc]
        self.prev = np.concatenate([[lm.BOS], self.x[:-1].astype(np.int64)])
        self.prev[self.starts] = lm.BOS
        self.begins = begins

    def documents(self):
        ends = np.concatenate([self.begins[1:], [self.n]])
        return [self.x[b:e].tobytes() for b, e in zip(self.begins, ends)]


class View:
    """Bytes at..at+size of the training text (train_end bytes), read with
    the whole of their first and last documents: the `skip` bytes before
    give the contexts, the memory of the document and the stack of the whole
    text, and every document of the view is left out of the memory it looks
    into, also the part of it beyond the view."""

    def __init__(self, data, begins, at, size, train_end):
        i = int(np.searchsorted(begins, at, side="right")) - 1
        j = int(np.searchsorted(begins, at + size - 1, side="right"))
        s, e = int(begins[i]), (int(begins[j]) if j < len(begins) else train_end)
        self.text = Text(data[s:e], first_source=i)
        self.skip = at - s
        self.at, self.size = at, size
        t, a, b = self.text, self.skip, self.skip + size
        # what a Lesson reads: the bytes of the view only
        self.x, self.prev, self.n = t.x[a:b], t.prev[a:b], size


class Memory:
    """One order of the memory of the corpus: sorted keys (context << 8 | byte)
    and their counts; for each context, where its keys begin, the times met,
    the number of different followers and the count of the commonest."""

    look = lm.Table.look
    follow = lm.Table.follow

    def __init__(self, pair, count, context=None, first=None, total=None, distinct=None, most=None):
        self.pair, self.count = pair, count
        if context is None:
            ctx = pair >> np.uint64(8)
            new = np.ones(len(pair), dtype=bool)
            new[1:] = ctx[1:] != ctx[:-1]
            first = np.flatnonzero(new)
            context = ctx[first]
            del ctx, new
            distinct = np.diff(np.append(first, len(pair)))
            total = np.add.reduceat(count, first) if len(pair) else count[:0]
            most = np.maximum.reduceat(count, first) if len(pair) else count[:0]
        self.context, self.first, self.total, self.distinct, self.most = context, first, total, distinct, most

    @staticmethod
    def counted(z, x):
        """The memory of the positions with contexts z and bytes x (one sort in place)."""
        keys = (z & lm.KEEP) | x.astype(np.uint64)
        keys.sort()
        new = np.ones(len(keys), dtype=bool)
        new[1:] = keys[1:] != keys[:-1]
        first = np.flatnonzero(new)
        del new
        pair = keys[first]
        count = np.diff(np.append(first, len(keys))).astype(np.uint32)
        return Memory(pair, count)

    def save(self, folder, name):
        for a in ("pair", "count", "context", "first", "total", "distinct", "most"):
            np.save(os.path.join(folder, "%s.%s.npy" % (name, a)), getattr(self, a))

    @staticmethod
    def load(folder, name):
        get = lambda a: np.load(os.path.join(folder, "%s.%s.npy" % (name, a)), mmap_mode="r")
        return Memory(*(get(a) for a in ("pair", "count", "context", "first", "total", "distinct", "most")))

    def without(self, z, x):
        """This memory less the counts of the positions (z, x), for the contexts
        those positions meet (the only ones they look up)."""
        part = Memory.counted(z, x)
        if not len(part.pair):
            return part
        ci = np.searchsorted(self.context, part.context)
        assert np.array_equal(np.asarray(self.context[ci]), part.context), "a context of the part is not in the whole"
        lo = np.asarray(self.first[ci]).astype(np.int64)
        lens = np.asarray(self.distinct[ci]).astype(np.int64)
        offsets = np.cumsum(lens) - lens
        idx = np.repeat(lo - offsets, lens) + np.arange(int(lens.sum()), dtype=np.int64)
        pair = np.asarray(self.pair[idx])
        count = np.asarray(self.count[idx]).astype(np.int64)
        at = np.searchsorted(pair, part.pair)
        assert np.array_equal(pair[at], part.pair), "a key of the part is not in the whole"
        count[at] -= part.count
        keep = count > 0
        return Memory(pair[keep], count[keep])


def stack_features(split, pairs):
    f = lm.Features(split.n, [p[1] for p in pairs])
    kind, depth, since, misfits, _, _ = lm.laws.run_stack(split.x, split.starts, pairs)
    f.kind, f.depth, f.since, f.misfits = kind.astype(np.int64), depth.astype(np.int64), since, misfits.astype(np.int64)
    return f


def layout(data, test="standard", small=0.0):
    """(train_end, valid, test) in bytes of enwik8; small cuts a miniature of the same layout."""
    if small:
        cut = int(small * MB)
        return int(cut * 0.8), (int(cut * 0.8), int(cut * 0.85)), (int(cut * 0.9), cut)
    return 90 * MB, (90 * MB, 91 * MB), ((95 * MB, 100 * MB) if test == "standard" else (92 * MB + MB // 2, 95 * MB))


def build(data, pairs, folder, test="standard", small=0.0):
    """Count the memory of the whole training text once (each order of GLOBAL
    to its files) and the features of the valid and the test text."""
    meta_path = os.path.join(folder, "meta.json")
    want = dict(version=VERSION, test=test, small=small, pairs=[list(p[:2]) for p in pairs],
                orders=[str(k) for k in lm.GLOBAL], local=[str(k) for k in lm.LOCAL])
    if os.path.exists(meta_path) and json.load(open(meta_path)).get("want") == want:
        return folder
    t0 = time.time()
    train_end, valid, test_range = layout(data, test, small)
    work = folder + ".new"
    if os.path.exists(work):
        shutil.rmtree(work)
    os.makedirs(work)
    whole = Text(data[:train_end])
    splits = {"valid": Text(data[valid[0]:valid[1]]), "test": Text(data[test_range[0]:test_range[1]])}
    feats = {name: stack_features(s, pairs) for name, s in splits.items()}
    counts = 0
    for k in list(dict.fromkeys(lm.GLOBAL + lm.LOCAL)):
        z = {name: lm.context_of(s, k) for name, s in splits.items()}
        if k in lm.GLOBAL:
            mem = Memory.counted(lm.context_of(whole, k), whole.x)
            mem.first = mem.first.astype(np.uint32)
            mem.distinct = mem.distinct.astype(np.uint16)
            counts += len(mem.pair)
            for name, s in splits.items():
                feats[name].set_global(lm.GLOBAL.index(k), mem, z[name], s.x)
            mem.save(work, "order-%s" % k)
            del mem
        if k in lm.LOCAL:
            for name, s in splits.items():
                feats[name].set_local(lm.LOCAL.index(k), z[name], s)
        lm.log("  cache: context %s done (%.0f s)" % (k, time.time() - t0))
    for name, f in feats.items():
        for a in ARRAYS:
            np.save(os.path.join(work, "%s.%s.npy" % (name, a)), getattr(f, a))
    json.dump(dict(want=want, counts=int(counts), bytes=int(whole.n), seconds=round(time.time() - t0)),
              open(os.path.join(work, "meta.json"), "w"))
    if os.path.exists(folder):
        shutil.rmtree(folder)
    os.replace(work, folder)
    lm.log("cache: the memory of the corpus holds %d counts from %d bytes of text, counted in %.0f s" % (
        counts, whole.n, time.time() - t0))
    return folder


def split_features(folder, name, pairs):
    """The features of the valid or the test text from the cache."""
    meta = json.load(open(os.path.join(folder, "meta.json")))
    assert meta["want"]["pairs"] == [list(p[:2]) for p in pairs], "the cache was built with another stack"
    f = lm.Features(0, [p[1] for p in pairs])
    for a in ARRAYS:
        setattr(f, a, np.load(os.path.join(folder, "%s.%s.npy" % (name, a))))
    return f


def features(view, pairs, folder):
    """The features of the bytes of a view: each half of its documents looks
    into the whole memory less all the bytes of that half of the view."""
    t = view.text
    f = stack_features(t, pairs)
    halves = [t.half == h for h in (0, 1)]
    for k in list(dict.fromkeys(lm.GLOBAL + lm.LOCAL)):
        z = lm.context_of(t, k)
        if k in lm.GLOBAL:
            whole = Memory.load(folder, "order-%s" % k)
            for mine in halves:
                f.set_global(lm.GLOBAL.index(k), whole.without(z[mine], t.x[mine]), z[mine], t.x[mine], rows=mine)
            del whole
        if k in lm.LOCAL:
            f.set_local(lm.LOCAL.index(k), z, t)
    return cut(f, view.skip, view.size)


def cut(f, skip, size):
    """The features of the bytes skip..skip+size (views: a copy would hold the
    features of a piece, about 3 GB, twice at once)."""
    g = lm.Features(0, f.closers)
    for a in ARRAYS:
        setattr(g, a, getattr(f, a)[skip:skip + size])
    return g
