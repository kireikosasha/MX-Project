"""Stage 191: are two folders of tables of the library the same?  The files build134.save writes are compared: for
every order the seven arrays of the memory and the two arrays of the commonest followers (the same type, the same
numbers), and bytes.txt.

    python same191.py --name NAME --a tables-of-the-pass/size-00090 --b tables-of-the-index/size-00090 --out J
"""
import argparse
import json
import os

import numpy as np

ORDERS = (8, 12, 16, 24, 32)
ARRAYS = ("pair", "count", "context", "first", "total", "distinct", "most", "top1", "top2")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    files, same, pairs, other = 0, 0, 0, []
    for k in ORDERS:
        for a in ARRAYS:
            name = "order-%d.%s.npy" % (k, a)
            one, two = (np.load(os.path.join(f, name)) for f in (args.a, args.b))
            files += 1
            if one.dtype == two.dtype and np.array_equal(one, two):
                same += 1
            else:
                other.append("%s (%s %s against %s %s)" % (name, one.dtype, one.shape, two.dtype, two.shape))
            if a == "pair":
                pairs += len(one)
    text = [open(os.path.join(f, "bytes.txt")).read() for f in (args.a, args.b)]
    files += 1
    if text[0] == text[1]:
        same += 1
    else:
        other.append("bytes.txt (%s against %s)" % (text[0].strip(), text[1].strip()))
    print("SAME191 %s: %d of %d files of the tables are the same (%d pairs of a context and a byte in the tables of "
          "the pass; %s bytes of the library)" % (args.name, same, files, pairs, text[0].strip()))
    for line in other:
        print("  not the same: %s" % line)
    with open(args.out, "w") as fh:
        json.dump(dict(files=files, same=same, pairs=pairs, bytes=int(text[0]), other=other), fh, indent=1)


if __name__ == "__main__":
    main()
