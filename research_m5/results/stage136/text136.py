"""Stage 136: ruwik9 and ruwik8 -- the first 10^9 and the first 10^8 bytes of a Russian Wikipedia dump, cut as enwik9
and enwik8 are cut from the English dump of March 2006.

The dump: ruwiki-20260401-pages-articles-multistream.xml.bz2 (archive.org, item wikipedia-20260401-ru-pages-articles,
6 065 874 249 bytes, sha1 2bcd769a3d13da78f831351c19eb6fcf0be56d1e).  Only its beginning is needed: the first
340 000 000 bytes of the file hold more than 10^9 bytes of text.

    python -I text136.py --head PATH/head.bz2 --out FOLDER
"""
import argparse
import bz2
import hashlib
import os

WHOLE, SMALL = 10 ** 9, 10 ** 8


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", required=True, help="the beginning of the dump (bz2, may be cut anywhere)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    big, small = os.path.join(args.out, "ruwik9"), os.path.join(args.out, "ruwik8")
    written, pages = 0, 0
    with bz2.open(args.head, "rb") as src, open(big, "wb") as out9, open(small, "wb") as out8:
        while written < WHOLE:
            piece = src.read(min(1 << 24, WHOLE - written))
            assert piece, "the beginning of the dump holds only %d bytes of text" % written
            out9.write(piece)
            if written < SMALL:
                out8.write(piece[:SMALL - written])
            pages += piece.count(b"\n  <page>")
            written += len(piece)
    print("the beginning of the dump: %d bytes, sha256 %s" % (os.path.getsize(args.head), digest(args.head)))
    print("ruwik9: %d bytes, about %d pages, sha256 %s" % (os.path.getsize(big), pages, digest(big)))
    print("ruwik8: %d bytes, sha256 %s" % (os.path.getsize(small), digest(small)))


if __name__ == "__main__":
    main()
