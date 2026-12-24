"""Stage 153 (the notebook): the tables of the library for several texts in one pass over enwik9.  The counting is that
of stage134/build134.py as stage133/library133.py runs it (enwik9 beyond its first 100 MB; --last stops early for a
quick check); as in stage151/build151.py the contexts of more texts are added to what is asked, here of both their
parts: the valid part and the test part of every text.  A table made for more contexts answers every one of them as a
table made for it alone (stage151/check151.py).

    python tables153.py --also school8 school8-2 ... -- --enwik8 enwik8 --enwik9 enwik9 --out tables --orders 8 12
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage133"))
import library133  # noqa: E402
from library133 import build134  # noqa: E402

ALSO = []
ONE = build134.asked_contexts


def asked_contexts(data, k):
    """The contexts of k bytes that the valid parts and the test parts of all the texts ask for."""
    parts = [ONE(data, k)]
    for path in ALSO:
        with open(path, "rb") as fh:
            more = fh.read()
        assert len(more) == len(data), path
        parts.append(ONE(more, k))
        del more
    return np.unique(np.concatenate(parts))


if __name__ == "__main__":
    assert "--also" in sys.argv and "--" in sys.argv, "--also TEXT [TEXT ...] -- the arguments of library133.py"
    a, b = sys.argv.index("--also"), sys.argv.index("--")
    assert a < b
    ALSO[:] = sys.argv[a + 1:b]
    sys.argv = sys.argv[:a] + sys.argv[b + 1:]
    build134.asked_contexts = asked_contexts
    build134.lm.log("tables153: %d more texts ask too: %s" % (len(ALSO), " ".join(os.path.basename(p) for p in ALSO)))
    library133.main()
