"""A trial: the public GloVe vectors (glove.6B.zip, the file of 100 numbers a word) put into the form of the counted
vectors of trial151/vectors.py (ids of point146.word_ids, vec), so that point152.py reads them unchanged.  Only the
words made of letters and digits and not longer than 32 bytes get a vector.  The zip is foreign data: it is read as
text, nothing of it is run.

    python3 -I glove154.py --zip glove.6B.zip --member glove.6B.100d.txt --out glove100.npz \
        --school SCHOOL8 [--counted v90s64.npz]
"""
import argparse
import io
import os
import sys
import time
import zipfile

import numpy as np

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(R, "stage146"))
import point146 as P  # noqa: E402
from point146 import IS_WORD, MAXLEN  # noqa: E402

MB = 10 ** 6


def words_of(x):
    w = IS_WORD[x]
    at = np.flatnonzero(w & ~np.concatenate([[False], w[:-1]]))
    stops = np.concatenate([np.flatnonzero(~w), [len(x)]])
    run = stops[np.searchsorted(stops, at)] - at
    keep = run <= MAXLEN
    return at[keep], run[keep]


def share(ids, x):
    at, run = words_of(x)
    wid = P.word_ids(x, at, run)
    return float(np.isin(wid, ids).mean()), len(wid)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--member", default="glove.6B.100d.txt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--school", required=True, help="school8 of stage 145: how many of its words get a vector")
    ap.add_argument("--counted", default=None, help="the counted vectors, for the same share")
    args = ap.parse_args()
    t0 = time.time()
    words, rows = [], []
    lines = 0
    with zipfile.ZipFile(args.zip) as z:
        with z.open(args.member) as fh:
            for raw in io.TextIOWrapper(fh, encoding="utf-8", errors="replace", newline="\n"):
                lines += 1
                parts = raw.rstrip("\n").split(" ")
                b = parts[0].encode("utf-8")
                if not 1 <= len(b) <= MAXLEN or not IS_WORD[np.frombuffer(b, dtype=np.uint8)].all():
                    continue
                words.append(b)
                rows.append(np.asarray(parts[1:], dtype=np.float32))
    dim = len(rows[0])
    assert all(len(r) == dim for r in rows)
    buf = np.frombuffer(b" ".join(words) + b" ", dtype=np.uint8)
    run = np.array([len(b) for b in words], dtype=np.int64)
    at = np.concatenate([[0], np.cumsum(run + 1)[:-1]])
    ids = P.word_ids(buf, at, run)
    _, first = np.unique(ids, return_index=True)
    first.sort()  # the file goes from the commonest word down: of words with one id the commoner stays
    ids, vec = ids[first], np.stack(rows)[first]
    assert np.isfinite(vec).all()
    cnt = np.arange(len(ids), 0, -1)  # no counts in the file: the order of the file stands for them
    np.savez(args.out, ids=ids, cnt=cnt, vec=vec.astype(np.float16))
    print("GLOVE154 %s: %d words in the file, %d made of letters and digits, %d different ids; %d numbers a word; "
          "the largest number %.2f (%.0f s)" % (args.member, lines, len(words), len(ids), dim, float(np.abs(vec).max()),
                                                 time.time() - t0), flush=True)
    with open(args.school, "rb") as fh:
        x = np.frombuffer(fh.read(), dtype=np.uint8)
    names = [("these vectors", ids)]
    if args.counted:
        names.append(("the counted vectors", np.load(args.counted)["ids"]))
    for label, lo, hi in (("the taught part of the school", 95 * MB, 100 * MB), ("the questions' megabyte", 90 * MB, 91 * MB)):
        for name, known in names:
            s, n = share(known, x[lo:hi])
            print("  %s, %d words: %.1f %% have one of %s" % (label, n, 100 * s, name), flush=True)
    print("GLOVE154 done: %s (%.0f s)" % (args.out, time.time() - t0), flush=True)


main()
