"""Stage 133: where on a split the bigger library takes its bits when the reader is not taught again.  The reading of
stage131/where131.py (by pages, by the strict mask, by the longest context met), for valid or the standard test, and
with the folder of the foreign tables given for each of the two readings: the same kept cell may be read twice.

    python where133.py --enwik8 PATH/enwik8 --split test --old A.keep --old-foreign ../stage123/data/cache-foreign \
        --new A.keep --new-foreign ../stage131/data/cache-foreign-big --strict ../stage131/data/strict/test-copies.npy
"""
import argparse
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage131"))
import where131  # noqa: E402
from where131 import cache, foreign123, lm, slow116  # noqa: E402

LN2 = where131.LN2
SMALL = where131.SMALL


def read(path, data, split, folder):
    """The log-likelihood of every place of the split under a kept cell, read with the tables of the folder (a cell
    without a foreign memory is read as it is, the folder is not used)."""
    k = torch.load(path, weights_only=False)
    stage = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(path))))  # STAGE/data/models/NAME.keep
    _, valid, test = cache.layout(data, k["test"])
    lo, hi = valid if split == "valid" else test
    closers = [p[1] for p in k["pairs"]]
    text = cache.Text(data[lo:hi])
    cache_dir = os.path.join(stage, k["cache"])
    if k.get("foreign"):
        model = foreign123.Reader(k["hidden"], closers=closers, experts=foreign123.EXPERTS,
                                  signals=foreign123.SIGNALS, size=k["size"], depth=k["depth"])
        memory = foreign123.Foreign(folder)
        lesson = foreign123.Lesson(text, foreign123.split_features(cache_dir, split, k["pairs"], memory, text))
        evaluate = foreign123.evaluate_stream
        del memory
    else:
        model = slow116.Reader(k["hidden"], closers=closers, experts=lm.EXPERTS, signals=lm.SIGNALS,
                               slow=k["slow"], size=k["size"])
        lesson = slow116.Lesson(text, slow116.split_features(cache_dir, split, k["pairs"]))
        evaluate = slow116.evaluate_stream
    model.load_state_dict(k["model"])
    model.eval()
    with torch.no_grad():
        r = evaluate(model, lesson, True)
    return r["ll"].double().numpy(), (lo, hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enwik8", required=True)
    ap.add_argument("--split", choices=("valid", "test"), required=True)
    ap.add_argument("--old", required=True)
    ap.add_argument("--old-foreign", default="")
    ap.add_argument("--new", required=True)
    ap.add_argument("--new-foreign", required=True)
    ap.add_argument("--strict", required=True)
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    data = open(args.enwik8, "rb").read()
    old, (lo, hi) = read(args.old, data, args.split, args.old_foreign)
    new, span = read(args.new, data, args.split, args.new_foreign)
    assert span == (lo, hi) and len(old) == len(new) == hi - lo
    whole = (new - old).sum()
    a, b = -old.mean() / LN2, -new.mean() / LN2
    lm.log("WHERE133 %s with %s against %s with %s on %s: bits %.4f -> %.4f (%+.2f %%)" % (
        os.path.basename(args.new), os.path.basename(args.new_foreign.rstrip("/")), os.path.basename(args.old),
        os.path.basename(args.old_foreign.rstrip("/")) or "no foreign memory", args.split, a, b, 100 * (b - a) / a))

    page, titles = where131.pages_of(data, lo, hi)
    n = len(titles)
    places = np.bincount(page, minlength=n)
    gain = np.bincount(page, weights=new - old, minlength=n)
    big = places >= SMALL
    order = np.argsort(-gain)
    lm.log("  pages: %d, of them %d with %d places or more; %d of these read better (%.1f %%), all pages: %d of %d" % (
        n, big.sum(), SMALL, (gain[big] > 0).sum(), 100 * (gain[big] > 0).mean(), (gain > 0).sum(), n))
    for top in (3, 10):
        lm.log("  the %d pages with the largest gain hold %.1f %% of the gain and %.1f %% of the places" % (
            top, 100 * gain[order[:top]].sum() / whole, 100 * places[order[:top]].sum() / len(old)))
    for i in order[:10]:
        w = page == i
        lm.log("    %-44s %6d places, bits %.4f -> %.4f, %5.1f %% of the gain" % (
            titles[i][:44], places[i], -old[w].mean() / LN2, -new[w].mean() / LN2, 100 * gain[i] / whole))
    lm.log("  the pages that lose the most:")
    for i in order[::-1][:3]:
        w = page == i
        lm.log("    %-44s %6d places, bits %.4f -> %.4f, %5.1f %% of the gain" % (
            titles[i][:44], places[i], -old[w].mean() / LN2, -new[w].mean() / LN2, 100 * gain[i] / whole))

    strict = np.load(args.strict).astype(bool)
    assert len(strict) == len(old)
    where131.line("only the foreign text knows (64)", strict, old, new, whole)
    where131.line("the rest", ~strict, old, new, whole)
    if args.old_foreign:
        text = cache.Text(data[lo:hi])
        before, after = where131.longest(args.old_foreign, text), where131.longest(args.new_foreign, text)
        where131.line("the context became longer", after > before, old, new, whole)
        where131.line("the context is the same", after == before, old, new, whole)
        for k in (0,) + tuple(foreign123.ORDERS):
            where131.line("longest in the bigger memory: %s" % ("none" if k == 0 else k), after == k, old, new, whole)


if __name__ == "__main__":
    main()
