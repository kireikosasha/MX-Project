"""Stage 144: the cell reads a text once, and what a pointer needs from it is kept in a folder -- the bytes, the pages,
the log-probability the cell gave to every byte and the states of the cell at the points and after the words.  With
the folder a pointer is taught and read without the cell (point144.py).

    python states144.py --keep CELL.keep --text TEXT --cache CACHE --foreign TABLES --split test --out FOLDER
    python states144.py --keep CELL.keep --text enwik8 --cache CACHE --foreign TABLES --piece 24 --size 8 --out FOLDER
"""
import argparse
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage141"))
import point141  # noqa: E402


def save(folder, points):
    os.makedirs(folder, exist_ok=True)
    np.save(os.path.join(folder, "x.npy"), np.asarray(points.x, dtype=np.uint8))
    np.save(os.path.join(folder, "doc.npy"), np.asarray(points.doc, dtype=np.int64))
    np.save(os.path.join(folder, "ll.npy"), points.ll.astype(np.float64))
    np.save(os.path.join(folder, "row.npy"), points.row.astype(np.int32))
    np.save(os.path.join(folder, "table.npy"), points.table)
    with open(os.path.join(folder, "done"), "w") as fh:
        fh.write("%d bytes, %d points, %d words, %.6f bits a byte\n" % (
            points.n, len(points.at), len(points.words), points.bits))


def load(folder):
    """The points of a kept text, as point141.points_of would give them."""
    assert os.path.exists(os.path.join(folder, "done")), "no kept states in %s" % folder
    get = lambda name, **kw: np.load(os.path.join(folder, name + ".npy"), **kw)
    points = point141.Points(get("x"), get("doc"))
    points.fill(get("ll"), get("row").astype(np.int64), get("table", mmap_mode="r"))
    return points


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--foreign", required=True)
    ap.add_argument("--split", choices=("valid", "test"))
    ap.add_argument("--piece", type=float, help="a piece of the taught part instead of a split: where it begins, MB")
    ap.add_argument("--size", type=float, default=8, help="MB of the piece")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    assert (args.split is None) != (args.piece is None)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    import cache114 as cache
    import foreign123
    from cache114 import lm
    if os.path.exists(os.path.join(args.out, "done")):
        lm.log("STATES144 %s is there" % args.out)
        return
    model, pairs, hidden = point141.cell_of(args.keep)
    data = open(args.text, "rb").read()
    memory = foreign123.Foreign(args.foreign)
    if args.split:
        _, valid, test = cache.layout(data, "standard")
        lo, hi = valid if args.split == "valid" else test
        text = cache.Text(data[lo:hi])
        lesson = foreign123.Lesson(text, foreign123.split_features(args.cache, args.split, pairs, memory, text))
        x, doc = text.x, text.doc
    else:
        train_end, _, _ = cache.layout(data, "standard")
        begins = cache.doc_starts(data[:train_end])
        view = cache.View(data, begins, int(args.piece * cache.MB), int(args.size * cache.MB), train_end)
        lesson = foreign123.Lesson(view, foreign123.features(view, pairs, args.cache, foreign=memory))
        x, doc = view.x, view.text.doc[view.skip:view.skip + view.size]
    x, doc = np.asarray(x), np.asarray(doc)
    points = point141.Points(x, doc)
    ll, row, table = point141.run_cell(model, lesson, points.places(), hidden)
    points.doc, points.row = doc, row
    points.fill(ll, row, table)
    save(args.out, points)
    lm.log("STATES144 %s %s: %d bytes read by the cell at %.4f bits, %d points, %d words, %d states kept in %s" % (
        os.path.basename(args.text), args.split or "%g..%g MB" % (args.piece, args.piece + args.size), points.n,
        points.bits, len(points.at), len(points.words), len(table), args.out))


if __name__ == "__main__":
    main()
