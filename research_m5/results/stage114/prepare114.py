"""Stage 114: count the memory of the corpus and the guesses once, before the runs
that read them start (several runs may then read one cache side by side).

    python prepare114.py PATH/enwik8 CACHE_FOLDER [standard|dev]
"""
import hashlib
import sys

import cache114 as cache
import tops114 as tops
from cache114 import lm

SHA256 = "2b49720ec4d78c3c9fabaee6e4179a5e997302b3a70029f30f2d582218c024a8"


def main():
    path, folder = sys.argv[1], sys.argv[2]
    test = sys.argv[3] if len(sys.argv) > 3 else "standard"
    data = open(path, "rb").read()
    assert len(data) == 10 ** 8 and hashlib.sha256(data).hexdigest() == SHA256, "not enwik8"
    first = cache.Text(data[:8 * cache.MB])
    pairs = lm.laws.find_stack(first.documents(), log=lm.log)
    cache.build(data, pairs, folder, test)
    tops.build(data, pairs, folder, test)
    lm.log("ready: %s" % folder)


if __name__ == "__main__":
    main()
