"""Stage 151: the tables of the library for several school texts in one pass over the library.  build134.py
(unchanged) keeps, of the foreign text, what follows the contexts that one text asks for (its valid part and its test
part); here the contexts of the test parts of more texts are added to what is asked, so that one pass over the
8.12 GB serves all of them.  A table made for more contexts answers every one of them as a table made for it alone.

    python build151.py --also data/school8-3 data/school8-4 ... -- --enwik8 data/school8-2 --enwik9 enwik9 \
        --more more-clean.xml --out data/tables --orders 8 --sizes 900
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage134"))
import build134  # noqa: E402

ALSO = []
ONE = build134.asked_contexts


def asked_contexts(data, k):
    """The contexts of k bytes that the valid part and the test part of the first text ask for, and the test parts
    of the other texts."""
    parts = [ONE(data, k)]
    for path in ALSO:
        with open(path, "rb") as fh:
            more = fh.read()
        assert len(more) == len(data)
        _, _, test = build134.cache.layout(more, "standard")
        parts.append(np.unique(build134.lm.context_of(build134.cache.Text(more[test[0]:test[1]]), k) >> build134.U8))
        del more
    return np.unique(np.concatenate(parts))


if __name__ == "__main__":
    assert "--also" in sys.argv and "--" in sys.argv, "--also TEXT [TEXT ...] -- the arguments of build134.py"
    a, b = sys.argv.index("--also"), sys.argv.index("--")
    assert a < b
    ALSO[:] = sys.argv[a + 1:b]
    sys.argv = sys.argv[:a] + sys.argv[b + 1:]
    build134.asked_contexts = asked_contexts
    build134.lm.log("build151: the test parts of %d more texts are asked for too: %s" % (
        len(ALSO), " ".join(os.path.basename(p) for p in ALSO)))
    build134.main()
