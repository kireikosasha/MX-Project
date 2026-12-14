"""Stage 113: the same exact parts as lm113.exact_parts, built faster.

lm113.exact_parts builds, for every order, three tables over 86-90 MB: the
memory that each half of the training documents looks into (the other half
plus the rest of the text) and the memory of the whole.  Each needs a sort of
90 million keys.  Here the table of the whole is built once (one sort in
place) and the table that half A looks into is the whole minus the counts of
half A (a sort of 4 million keys): the same counts exactly, since every key
of half A is a key of the whole.  The contexts, the totals, the numbers of
different followers and the commonest counts are read from the sorted keys
by their boundaries, without sorting again.

Only for the memory as lm113 builds it with LEAST = 1 (no budget): with a
budget the counts kept depend on the table and this shortcut does not apply.

    import fast113; fast113.install()      # lm113.exact_parts becomes the fast one
"""
import numpy as np

import lm113 as lm


class Sorted:
    """A table of one order from sorted unique keys (context << 8 | byte) and their counts."""

    def __init__(self, pair, count):
        self.pair, self.count = pair, count
        ctx = pair >> np.uint64(8)
        new = np.ones(len(pair), dtype=bool)
        new[1:] = ctx[1:] != ctx[:-1]
        first = np.flatnonzero(new)
        self.context = ctx[first]
        del ctx, new
        self.distinct = np.diff(np.append(first, len(pair)))
        self.total = np.add.reduceat(count, first)
        self.most = np.maximum.reduceat(count, first)

    look = lm.Table.look
    follow = lm.Table.follow


def counted(z, x):
    """Sorted unique keys and their counts (one sort in place)."""
    keys = (z & lm.KEEP) | x.astype(np.uint64)
    keys.sort()
    new = np.ones(len(keys), dtype=bool)
    new[1:] = keys[1:] != keys[:-1]
    first = np.flatnonzero(new)
    del new
    pair = keys[first]
    count = np.diff(np.append(first, len(keys))).astype(np.int64)
    return pair, count


def minus(pair, count, sub_pair, sub_count):
    """The counts of (pair, count) less those of (sub_pair, sub_count); keys left with no count are dropped."""
    at = np.searchsorted(pair, sub_pair)
    assert np.array_equal(pair[at], sub_pair), "a key of the part is not in the whole"
    left = count.copy()
    left[at] -= sub_count
    keep = left > 0
    return pair[keep], left[keep]


def exact_parts(train, valid, test, pairs, more=None):
    assert lm.LEAST == 1 and lm.SPARE == 0.0, "the fast build is only for the memory with no budget"
    closers = [p[1] for p in pairs]
    feats = {}
    for name, split in (("train", train), ("valid", valid), ("test", test)):
        kind, depth, since, misfits, _, _ = lm.laws.run_stack(split.x, split.starts, pairs)
        f = lm.Features(split.n, closers)
        f.kind, f.depth, f.since, f.misfits = kind.astype(np.int64), depth.astype(np.int64), since, misfits.astype(np.int64)
        feats[name] = f
    a, b = train.half == 0, train.half == 1
    counts = 0
    for k in list(dict.fromkeys(lm.GLOBAL + lm.LOCAL)):
        zt, zv, zs = (lm.context_of(s, k) for s in (train, valid, test))
        if k in lm.GLOBAL:
            j = lm.GLOBAL.index(k)
            if more is not None:
                zm = lm.context_of(more, k)
                pair, count = counted(np.concatenate([zt, zm]), np.concatenate([train.x, more.x]))
                del zm
            else:
                pair, count = counted(zt, train.x)
            for mine in (a, b):
                p, c = minus(pair, count, *counted(zt[mine], train.x[mine]))
                feats["train"].set_global(j, Sorted(p, c), zt[mine], train.x[mine], rows=mine)
                del p, c
            table = Sorted(pair, count)
            counts += len(table.pair)
            for name, split, z in (("valid", valid, zv), ("test", test, zs)):
                feats[name].set_global(j, table, z, split.x)
            del table, pair, count
        if k in lm.LOCAL:
            j = lm.LOCAL.index(k)
            for name, split, z in (("train", train, zt), ("valid", valid, zv), ("test", test, zs)):
                feats[name].set_local(j, z, split)
        lm.log("  context %s done" % (k,))
    lm.log("the memory of the corpus holds %d counts from %d bytes of text" % (
        counts, train.n + (more.n if more is not None else 0)))
    return feats


def install():
    lm.exact_parts = exact_parts
