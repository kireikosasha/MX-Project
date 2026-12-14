"""Check of cache114.py on a miniature of enwik8: the features of a view and of
the valid and the test text are the same numbers as those of tables built
directly (lm113.Table over all the training text less the half of the view;
the memory of the document and the stack over the whole training text).

    python check114.py PATH/enwik8 CACHE_FOLDER [MB]
"""
import sys

import numpy as np

import cache114 as cache
from cache114 import lm


def main():
    path, folder = sys.argv[1], sys.argv[2]
    small = float(sys.argv[3]) if len(sys.argv) > 3 else 6.0
    data = open(path, "rb").read()
    train_end, valid, test = cache.layout(data, "standard", small)
    piece = cache.MB
    begins = cache.doc_starts(data[:train_end])
    pairs = lm.laws.find_stack(cache.Text(data[:piece]).documents())
    cache.build(data, pairs, folder, "standard", small)
    whole = cache.Text(data[:train_end])
    bad = 0
    for at in (0, piece, 3 * piece):
        view = cache.View(data, begins, at, piece, train_end)
        fast = cache.features(view, pairs, folder)
        s = at - view.skip
        e = s + view.text.n
        direct = cache.stack_features(whole, pairs)
        for k in list(dict.fromkeys(lm.GLOBAL + lm.LOCAL)):
            z = lm.context_of(whole, k)
            if k in lm.GLOBAL:
                for h in (0, 1):
                    out = np.zeros(whole.n, dtype=bool)
                    out[s:e] = whole.half[s:e] == h
                    table = lm.Table(z[~out], whole.x[~out])
                    direct.set_global(lm.GLOBAL.index(k), table, z[out], whole.x[out], rows=out)
            if k in lm.LOCAL:
                direct.set_local(lm.LOCAL.index(k), z, whole)
        want = cache.cut(direct, at, piece)
        for a in cache.ARRAYS:
            same = np.array_equal(getattr(fast, a), getattr(want, a))
            bad += not same
            if not same:
                print("view at %d: %s differs (%d of %d)" % (at, a, int((getattr(fast, a) != getattr(want, a)).sum()),
                                                            getattr(want, a).size))
        print("view at %d MB (skip %d, %d bytes read): %s" % (at // cache.MB, view.skip, view.text.n,
                                                            "the same" if not bad else "DIFFERENT"), flush=True)
    for name, (a, b) in (("valid", valid), ("test", test)):
        split = cache.Text(data[a:b])
        direct = cache.stack_features(split, pairs)
        for k in list(dict.fromkeys(lm.GLOBAL + lm.LOCAL)):
            z = lm.context_of(split, k)
            if k in lm.GLOBAL:
                direct.set_global(lm.GLOBAL.index(k), lm.Table(lm.context_of(whole, k), whole.x), z, split.x)
            if k in lm.LOCAL:
                direct.set_local(lm.LOCAL.index(k), z, split)
        got = cache.split_features(folder, name, pairs)
        for x in cache.ARRAYS:
            same = np.array_equal(getattr(got, x), getattr(direct, x))
            bad += not same
            if not same:
                print("%s: %s differs" % (name, x))
        print("%s: %s" % (name, "the same" if not bad else "DIFFERENT"), flush=True)
    print("CHECK", "passed" if not bad else "FAILED")


if __name__ == "__main__":
    main()
