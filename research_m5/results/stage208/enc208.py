"""Stage 208: the floor of the ladder -- no net reads the text.

The reader of the device (span177.py) takes of a text a state for every place where a word may begin and where a
word ends, kept in a folder by states144.py.  The cell makes them by reading bytes, a small BERT (stage 205) by
reading pieces of words.  Here nothing reads and nothing is taught: a place gets what can be said of the last word
that ends at the place or before it and of the signs between that word and the place --

    counted   100 numbers: the vector of the word counted from the library (stage 201: the pairs of neighbour words
              of the first 900 MB of enwik9, a decomposition, nothing taught); zeros for a word with no vector, and
              for every word with --kind letters
    shape     12 numbers of the look of the word: a capital first, all capitals, a capital inside, all small, a
              digit, a digit first, all digits, four digits, one or two digits, a byte of UTF-8, one byte, its length
    letters   104 numbers: the runs of one, two and three bytes of the word in lower case, with a mark at each end,
              each put by a fixed hash into one of the numbers with a sign; the length of the whole is 1
    signs     40 numbers: how many times each sign (a blank, a new line, a comma, a bracket ...) stands between the
              word and the place (the last 16 bytes), how long that gap is, whether it is one blank, whether a
              paragraph ends in it, whether it is longer than 16 bytes

So the state before a word tells the word before it and the signs between the two, the state after a word tells the
word itself: 256 numbers, as wide as the states of the cell dm-256.  No word sees a word after it.

    python enc208.py states --kind words|letters [--vectors V.npz] --text TEXT --out FOLDER [--bytes N]

--bytes N reads only the first N bytes of the test part of the text (a check).
"""
import argparse
import os
import string
import sys
import time
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.environ.get("MX_RESULTS") or os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(R, "stage144"))
sys.path.insert(0, os.path.join(R, "stage146"))
import states144  # noqa: E402  (it puts the stages of the cell on the path)
import point146  # noqa: E402

point141 = states144.point141
T0 = time.time()
COUNTED, SHAPE, LETTERS, SIGNS = 100, 12, 104, 40
WORD = COUNTED + SHAPE + LETTERS
WIDTH = WORD + SIGNS
GAP = 16  # the bytes before a place that are looked at for signs
SCALE = 4.0  # a vector of the length 1 is made so many times longer: its numbers are about as large as a state's
MARKS = b"\n \t" + string.punctuation.encode()  # the signs that are told apart; every other byte is one more sign
BUCKET = np.full(256, len(MARKS), dtype=np.int64)
for _i, _b in enumerate(MARKS):
    BUCKET[_b] = _i
assert len(MARKS) + 1 + 4 == SIGNS and WIDTH == 256


def log(s):
    print("%s (%.0f s)" % (s, time.time() - T0), flush=True)


def text_of(path, limit=0):
    """The bytes and the pages of the test part of a text, as states144.py takes them."""
    import cache114 as cache
    data = open(path, "rb").read()
    _, _, (lo, hi) = cache.layout(data, "standard")
    if limit:
        hi = min(hi, lo + limit)
    text = cache.Text(data[lo:hi])
    return np.asarray(text.x), np.asarray(text.doc)


def shape_of(w):
    """The look of a word (its bytes as written): 12 numbers."""
    digits = w.isdigit()
    return (w[:1].isupper(), len(w) > 1 and w.isupper(), any(65 <= b <= 90 for b in w[1:]) and not w.isupper(),
            w.islower(), any(48 <= b <= 57 for b in w), 48 <= w[0] <= 57, digits, digits and len(w) == 4,
            digits and len(w) <= 2, any(b >= 0x80 for b in w), len(w) == 1, min(len(w), 16) / 16.0)


def letters_of(w):
    """The runs of one, two and three bytes of a word in lower case with a mark at each end, hashed: 104 numbers."""
    low = b"<" + w.lower() + b">"
    v = np.zeros(LETTERS, dtype=np.float32)
    for n in (1, 2, 3):
        for i in range(len(low) - n + 1):
            h = zlib.crc32(low[i:i + n], n)
            v[h % LETTERS] += 1.0 if (h >> 20) & 1 else -1.0
    return v / max(float(np.sqrt((v * v).sum())), 1e-6)


def words_of(x, points, vectors):
    """The words of the text as they are written: which of the different ones each is, and the numbers of every
    different one -- [counted | shape | letters]; the share of the words that have a counted vector."""
    raw = x.tobytes()
    at, run = points.at[points.words], points.run[points.words]
    seen, first, which = {}, [], np.empty(len(at), dtype=np.int64)
    for i, (a, r) in enumerate(zip(at.tolist(), run.tolist())):
        w = raw[a:a + r]
        u = seen.get(w)
        if u is None:
            u = seen[w] = len(seen)
            first.append(i)  # where the word stands for the first time
        which[i] = u
    first = np.array(first, dtype=np.int64)
    table = np.zeros((len(seen), WORD), dtype=np.float32)
    for w, u in seen.items():
        table[u, COUNTED:COUNTED + SHAPE] = shape_of(w)
        table[u, COUNTED + SHAPE:] = SCALE * letters_of(w)
    hit = np.zeros(len(seen), dtype=bool)
    if vectors:
        k = np.load(vectors)
        assert k["vec"].shape[1] == COUNTED, "the counted vectors are %d numbers wide" % k["vec"].shape[1]
        order = np.argsort(k["ids"], kind="stable")
        ids = k["ids"][order]
        own = point146.word_ids(x, at[first], run[first])  # the number of a word: of its bytes in lower case
        pos = np.minimum(np.searchsorted(ids, own), len(ids) - 1)
        hit = ids[pos] == own
        vec = k["vec"][order[pos[hit]]].astype(np.float32)
        table[hit, :COUNTED] = SCALE * vec / np.maximum(np.sqrt((vec * vec).sum(1, keepdims=True)), 1e-6)
    return which, table, float(hit[which].mean()) if len(which) else 0.0, float(hit.mean()) if len(hit) else 0.0


def states_of(x, points, which, wtab, chunk=1 << 18):
    """The state of every place: the last word that ends at the place or before it, and the signs after it."""
    places = points.places()
    last = np.searchsorted(points.ends, places, side="right") - 1
    table = np.zeros((len(places), WIDTH), dtype=np.float16)
    for s in range(0, len(places), chunk):
        p, k = places[s:s + chunk], last[s:s + chunk]
        ok = k >= 0
        part = np.zeros((len(p), WIDTH), dtype=np.float32)
        part[ok, :WORD] = wtab[which[k[ok]]]
        gap = np.where(ok, p - points.ends[np.maximum(k, 0)], 0)
        count = np.zeros((len(p), len(MARKS) + 1), dtype=np.float32)
        for j in range(GAP):
            rows = np.flatnonzero(gap > j)
            np.add.at(count, (rows, BUCKET[x[p[rows] - 1 - j]]), 1.0)
        part[:, WORD:WORD + len(MARKS) + 1] = np.minimum(count, 2.0) / 2.0
        tail = WORD + len(MARKS) + 1
        part[:, tail] = np.minimum(gap, GAP) / float(GAP)
        part[:, tail + 1] = (gap == 1) & (count[:, BUCKET[32]] == 1)
        part[:, tail + 2] = count[:, BUCKET[10]] >= 2
        part[:, tail + 3] = gap > GAP
        table[s:s + chunk] = part.astype(np.float16)
    return places, table


def states(args):
    if os.path.exists(os.path.join(args.out, "done")):
        log("ENC208 %s is there" % args.out)
        return
    assert (args.kind == "words") == bool(args.vectors), "the counted vectors go with --kind words and only with it"
    x, doc = text_of(args.text, args.bytes)
    points = point141.Points(x, doc)
    which, wtab, share, share_new = words_of(x, points, args.vectors)
    places, table = states_of(x, points, which, wtab)
    row = np.full(len(x), -1, dtype=np.int64)
    row[places] = np.arange(len(places))
    points.doc, points.row = doc, row
    points.fill(np.zeros(len(x), dtype=np.float64), row, table)
    states144.save(args.out, points)
    log("ENC208 %s: %d bytes, no net reads them (%s): %d points, %d words, %d different as they are written; %s; "
        "%d states of %d numbers kept in %s" % (
            os.path.basename(args.text), len(x), args.kind, len(points.at), len(which), len(wtab),
            "a word has a counted vector at %.1f %% of the places (%.1f %% of the different words)" % (
                100 * share, 100 * share_new) if args.vectors else "no counted vector is given",
            len(table), table.shape[1], args.out))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("states")
    s.add_argument("--kind", choices=("words", "letters"), required=True)
    s.add_argument("--vectors", default="", help="ids, vec of words counted in stage 201 (--kind words)")
    s.add_argument("--text", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--bytes", type=int, default=0)
    s.set_defaults(fn=states)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
