"""Stage 131: the pages of a later Wikipedia dump that enwik9 does not have.

enwik9 is the first 10^9 bytes of the dump of 3 March 2006; its pages go in the order of their ids and stop inside
page 326490.  The dump of 30 November 2006 (enwiki-20061130-pages-articles.xml.bz2, archive.org) has the same form.
Its pages with an id above --after are written out as they stand: other pages than those of enwik8 and enwik9, so no
later version of an article that the cell is tested on gets into the library.

    python extract131.py --dump PATH/enwiki-20061130-pages-articles.xml.bz2 --after 326490 --out PATH/more.xml
"""
import argparse
import bz2
import re
import time

PAGE = re.compile(rb"  <page>\s*<title>[^<]*</title>\s*<id>(\d+)</id>")
STEP = 16 << 20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--after", type=int, required=True, help="the last page id of the library there is already")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=float, default=0, help="stop after this many MB written (0: all)")
    args = ap.parse_args()
    t0 = time.time()
    pages = kept = written = read = disorder = 0
    last, largest, shown = -1, -1, 0
    buf = b""
    with bz2.open(args.dump, "rb") as src, open(args.out, "wb") as out:
        while True:
            piece = src.read(STEP)
            read += len(piece)
            buf += piece
            marks = [(m.start(), int(m.group(1))) for m in PAGE.finditer(buf)]
            if piece:  # the last page of the buffer may be cut: it waits for the next piece
                done = marks[:-1]
                end = marks[-1][0] if marks else 0
            else:
                done = marks
                end = buf.rfind(b"</mediawiki>")
                end = len(buf) if end < 0 else end
            for i, (a, ident) in enumerate(done):
                b = done[i + 1][0] if i + 1 < len(done) else end
                pages += 1
                disorder += ident < last
                last = ident
                largest = max(largest, ident)
                if ident > args.after:
                    out.write(buf[a:b])
                    kept += 1
                    written += b - a
            buf = buf[end:] if piece else b""
            if read - shown >= 500 << 20 or not piece:
                shown = read
                print("extract131: %d MB read, %d pages, %d kept, %d MB written (%.0f s)" % (
                    read >> 20, pages, kept, written // 10 ** 6, time.time() - t0), flush=True)
            if not piece or (args.limit and written >= args.limit * 10 ** 6):
                break
    print("extract131 done: %d pages, %d kept (id above %d), %d bytes written, largest id %d, "
          "%d pages out of the order of ids (%.0f s)" % (pages, kept, args.after, written, largest, disorder,
                                                         time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
