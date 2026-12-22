"""Stage 131: the new text without the pages that pages131.py lists (data/pages/out.npy): the pages with the title
of a page of enwik9 and the pages that hold a long verbatim piece of enwik8.  Every other page is copied as it is, in
the same order.

    python clean131.py --more more.xml --pages data/pages --out more-clean.xml
"""
import argparse
import os
import time

import numpy as np

HEAD = b"  <page>\n    "  # stands right before the title of every page


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--more", required=True)
    ap.add_argument("--pages", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    t0 = time.time()
    at = np.load(os.path.join(args.pages, "at.npy")) - len(HEAD)
    out = np.load(os.path.join(args.pages, "out.npy"))
    size = os.path.getsize(args.more)
    edge = np.concatenate([at, [size]])
    assert at[0] == 0 and len(out) == len(at), "the list is not of this text"
    kept = dropped = 0
    with open(args.more, "rb") as f, open(args.out + ".new", "wb") as g:
        i, n = 0, len(at)
        while i < n:
            j = i
            while j < n and out[j] == out[i] and edge[j] - edge[i] < (1 << 26):
                j += 1
            f.seek(int(edge[i]))
            piece = f.read(int(edge[j] - edge[i]))
            assert piece.startswith(HEAD + b"<title>"), "a page does not begin where the list says"
            if out[i]:
                dropped += len(piece)
            else:
                g.write(piece)
                kept += len(piece)
            i = j
    os.replace(args.out + ".new", args.out)
    print("clean131: %d pages and %d bytes left out, %d pages and %d bytes kept (%.0f s)" % (
        out.sum(), dropped, (~out).sum(), kept, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
