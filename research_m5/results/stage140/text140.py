"""Stage 140: a text of 10^9 bytes and its first 10^8 bytes cut from the beginning of a Wikipedia dump, as enwik9 and
enwik8 are cut from the English dump of March 2006 and ruwik9 and ruwik8 from the Russian one (stage 136).

The dump of the stage: elwiki-20260301-pages-articles-multistream.xml.bz2 (archive.org, item
wikipedia-20260301-el-pages-articles, 624 194 229 bytes, sha1 0710079beb1a68d9291fad27e2350bda0b6f19a8).  Only its
beginning is needed: the first 400 000 000 bytes of the file.

    python -I text140.py --head PATH/head.bz2 --out FOLDER --name elwik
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
    ap.add_argument("--name", required=True, help="the texts are written as NAME9 and NAME8")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    big, small = os.path.join(args.out, args.name + "9"), os.path.join(args.out, args.name + "8")
    written, pages = 0, 0
    with bz2.open(args.head, "rb") as src, open(big + ".part", "wb") as out9, open(small + ".part", "wb") as out8:
        while written < WHOLE:
            piece = src.read(min(1 << 24, WHOLE - written))
            assert piece, "the beginning of the dump holds only %d bytes of text" % written
            out9.write(piece)
            if written < SMALL:
                out8.write(piece[:SMALL - written])
            pages += piece.count(b"\n  <page>")
            written += len(piece)
    os.replace(big + ".part", big)
    os.replace(small + ".part", small)
    print("the beginning of the dump: %d bytes, sha256 %s" % (os.path.getsize(args.head), digest(args.head)))
    print("%s9: %d bytes, about %d pages, sha256 %s" % (args.name, os.path.getsize(big), pages, digest(big)))
    print("%s8: %d bytes, sha256 %s" % (args.name, os.path.getsize(small), digest(small)))


if __name__ == "__main__":
    main()
