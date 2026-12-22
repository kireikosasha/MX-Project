"""Stage 131: which of the new pages repeat enwik8.

The pages of extract131.py were taken by number (above the last page of enwik9), on the belief that a page keeps its
number.  It does not always: a page deleted and restored gets a new number, so later versions of pages of enwik8 stand
among the new pages under their old titles.  This program finds them, and every other new page that holds a long
verbatim piece of enwik8:

  --index   the place and the title of every new page, and the titles of enwik9 (the first 100 MB apart);
  --part    for one part of the new text: for every page, the number of places whose context of 64 bytes stands
            somewhere in enwik8 (in all of it, in valid, in the test) and the longest run of such places;
  --join    the table, and the list of pages to leave out: a page with the title of a page of enwik9, or with a run
            of at least 256 such places (a verbatim piece of enwik8 of 320 bytes or more).

    python pages131.py --enwik8 E8 --enwik9 E9 --more more.xml --out data/pages --index
    python pages131.py --enwik8 E8 --more more.xml --out data/pages --part 0 --of 4      (and 1, 2, 3)
    python pages131.py --enwik8 E8 --more more.xml --out data/pages --join
"""
import argparse
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage122"))
import probe122  # noqa: E402
from probe122 import MB, U, cache, probe115, log  # noqa: E402

K, LONG, PIECE, OVER = 64, 256, 30 * MB, 160
TITLE = re.compile(rb"<title>([^<]*)</title>")


def contexts(x, lo, hi):
    """The sorted contexts of K bytes of the places lo..hi of x."""
    out = []
    for a in range(lo, hi, PIECE):
        b, a0 = min(a + PIECE, hi), max(a - OVER, 0)
        out.append(np.unique(probe115.hash_of(x[a0:b], K)[a - a0:] >> U(8)))
    return np.unique(np.concatenate(out))


def titles_of(path):
    """(place, title) of every page of an XML text."""
    at, names = [], []
    with open(path, "rb") as f:
        base, tail, last = 0, b"", -1
        while True:
            c = f.read(64 * MB)
            if not c:
                break
            buf = tail + c
            for m in TITLE.finditer(buf):
                place = base - len(tail) + m.start()
                if place > last:  # the tail of the piece before is read twice
                    last = place
                    at.append(place)
                    names.append(m.group(1))
            base += len(c)
            tail = buf[-600:]
    return np.array(at, np.int64), names


def index(args):
    t0 = time.time()
    at, names = titles_of(args.more)
    _, first = titles_of(args.enwik8)
    _, all9 = titles_of(args.enwik9)
    np.save(os.path.join(args.out, "at.npy"), at)
    for name, v in (("titles", names), ("enwik8-titles", sorted(set(first))), ("enwik9-titles", sorted(set(all9)))):
        with open(os.path.join(args.out, name + ".txt"), "wb") as f:
            f.write(b"\n".join(v) + b"\n")
    x = np.frombuffer(open(args.enwik8, "rb").read(), np.uint8)
    _, valid, test = cache.layout(x, "standard")
    np.save(os.path.join(args.out, "ctx-all.npy"), contexts(x, 0, len(x)))
    np.save(os.path.join(args.out, "ctx-valid.npy"), contexts(x, *valid))
    np.save(os.path.join(args.out, "ctx-test.npy"), contexts(x, *test))
    log("pages131 index: %d new pages, %d titles in the first 100 MB of enwik9, %d in all of it (%.0f s)" % (
        len(at), len(set(first)), len(set(all9)), time.time() - t0))


def met(q, h):
    i = np.searchsorted(q, h).clip(0, len(q) - 1)
    return q[i] == h


def part(args):
    t0 = time.time()
    at = np.load(os.path.join(args.out, "at.npy"))
    size = os.path.getsize(args.more)
    edge = np.concatenate([at, [size]])  # a page is taken from its title to the next title
    sets = [np.load(os.path.join(args.out, "ctx-%s.npy" % n), mmap_mode="r") for n in ("all", "valid", "test")]
    sets = [np.asarray(s) if i else s for i, s in enumerate(sets)]
    n = len(at)
    cut = np.searchsorted(at, np.linspace(at[0], size, args.of + 1)[1:-1])
    first, last = ([0] + list(cut))[args.part], (list(cut) + [n])[args.part]
    total = np.zeros((last - first, 3), np.int64)
    longest = np.zeros(last - first, np.int64)
    p = first
    while p < last:
        q = min(max(int(np.searchsorted(edge, edge[p] + PIECE, side="right")) - 1, p + 1), last)
        a, b = int(edge[p]), int(edge[q])
        a0 = max(a - OVER, 0)
        h = probe115.hash_of(probe122.read(args.more, a0, b), K)[a - a0:] >> U(8)
        start = edge[p:q] - a
        page = np.repeat(np.arange(q - p), np.diff(np.concatenate([start, [b - a]])))
        for j, s in enumerate(sets):
            m = met(s, h)
            total[p - first:q - first, j] = np.bincount(page[m], minlength=q - p)
            if j == 0:
                m[start] = False  # a run does not go over the start of a page
                d = np.diff(np.concatenate([[0], m.astype(np.int8), [0]]))
                st, en = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
                if len(st):
                    np.maximum.at(longest, p - first + page[st], en - st)
        del h, page, m
        p = q
        log("pages131 part %d: %d of %d pages (%.0f s)" % (args.part, p - first, last - first, time.time() - t0))
    np.savez(os.path.join(args.out, "part-%d-of-%d.npz" % (args.part, args.of)), first=first, total=total,
             longest=longest)


def join(args):
    at = np.load(os.path.join(args.out, "at.npy"))
    size = os.path.getsize(args.more)
    sizes = np.diff(np.concatenate([at, [size]]))
    read = lambda n: open(os.path.join(args.out, n + ".txt"), "rb").read().split(b"\n")[:-1]
    names, t8, t9 = read("titles"), set(read("enwik8-titles")), set(read("enwik9-titles"))
    parts = sorted((f for f in os.listdir(args.out) if f.startswith("part-")), key=lambda f: int(f.split("-")[1]))
    parts = [np.load(os.path.join(args.out, f)) for f in parts]
    total = np.concatenate([p["total"] for p in parts])
    longest = np.concatenate([p["longest"] for p in parts])
    assert len(total) == len(at) == len(names), "the parts do not cover the pages"
    in8 = np.array([t in t8 for t in names])
    in9 = np.array([t in t9 for t in names])
    say = lambda label, m: log("  %-58s %8d pages %12d bytes (%.3f %%)  places of valid %7d  of the test %7d" % (
        label, m.sum(), sizes[m].sum(), 100 * sizes[m].sum() / size, total[m, 1].sum(), total[m, 2].sum()))
    log("PAGES131 %d new pages, %d bytes; places whose context of %d bytes stands in valid: %d, in the test: %d" % (
        len(at), size, K, total[:, 1].sum(), total[:, 2].sum()))
    say("with the title of a page of enwik8", in8)
    say("with the title of a page of enwik9 beyond 100 MB", in9 & ~in8)
    for run in (64, 128, 256, 512, 1024, 4096):
        say("with a run of %d places or more, other titles" % run, (longest >= run) & ~in9)
    say("with the title of enwik8 and no run of %d" % LONG, in8 & (longest < LONG))
    out = in9 | (longest >= LONG)
    say("left out (a title of enwik9, or a run of %d or more)" % LONG, out)
    say("kept", ~out)
    np.save(os.path.join(args.out, "out.npy"), out)
    order = np.argsort(-longest * (~in9))[:args.show]
    for i in order:
        log("    run %6d  places %7d of %7d bytes  %s" % (longest[i], total[i, 0], sizes[i],
                                                         names[i].decode("utf-8", "replace")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enwik8", required=True)
    ap.add_argument("--enwik9", default="")
    ap.add_argument("--more", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--index", action="store_true")
    ap.add_argument("--join", action="store_true")
    ap.add_argument("--part", type=int, default=-1)
    ap.add_argument("--of", type=int, default=4)
    ap.add_argument("--show", type=int, default=40)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.index:
        index(args)
    elif args.join:
        join(args)
    else:
        part(args)


if __name__ == "__main__":
    main()
