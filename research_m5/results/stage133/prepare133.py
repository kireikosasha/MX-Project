"""Stage 133 (the notebook): what a kept cell needs to be read on valid and on the standard test -- the memory of the
corpus and the features of the two splits, counted once, exactly as the taught runs count them when they start
(stage124/rotate124.py): the memory of the 90 MB, the first guesses, the second guesses.  What is there is not counted
again.

    python prepare133.py PATH/enwik8 CACHE_FOLDER
"""
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage114"))
import cache114 as cache  # noqa: E402
import second114  # noqa: E402
import tops114 as tops  # noqa: E402
from cache114 import lm  # noqa: E402

SHA256 = "2b49720ec4d78c3c9fabaee6e4179a5e997302b3a70029f30f2d582218c024a8"


def main():
    path, folder = sys.argv[1], sys.argv[2]
    data = open(path, "rb").read()
    assert len(data) == 10 ** 8 and hashlib.sha256(data).hexdigest() == SHA256, "not enwik8"
    first = cache.Text(data[:8 * cache.MB])
    pairs = lm.laws.find_stack(first.documents(), log=lm.log)
    cache.build(data, pairs, folder, "standard")
    tops.build(data, pairs, folder, "standard")
    second114.build(data, pairs, folder, "standard")
    lm.log("ready: %s" % folder)


if __name__ == "__main__":
    main()
