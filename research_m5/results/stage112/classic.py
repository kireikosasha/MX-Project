"""Stage 112, for reference: ordinary compressors on the same text.

    python classic.py dev > logs/dev/classic.txt
    python classic.py test > logs/test/classic.txt

For each corpus: bits per byte of the test text packed by xz and by bz2 on
its own, and by xz after it has packed the training text (the extra bytes
that the test text adds).  A compressor learns as it reads, so "on its own"
it has seen nothing but the test text itself.
"""
import bz2
import lzma
import os
import sys

from run112 import DATA, SETS

FILTERS = [{"id": lzma.FILTER_LZMA2, "preset": 9 | lzma.PRESET_EXTREME, "dict_size": 64 << 20}]


def xz(data):
    return len(lzma.compress(data, format=lzma.FORMAT_RAW, filters=FILTERS))


def main():
    for corpus in SETS[sys.argv[1]]:
        train = open(os.path.join(DATA, corpus, "train.bin"), "rb").read()
        test = open(os.path.join(DATA, corpus, "test.bin"), "rb").read()
        print("CLASSIC %s xz-alone %.4f xz-after-train %.4f bz2-alone %.4f" % (
            corpus, 8 * xz(test) / len(test), 8 * (xz(train + test) - xz(train)) / len(test),
            8 * len(bz2.compress(test, 9)) / len(test)), flush=True)


if __name__ == "__main__":
    main()
