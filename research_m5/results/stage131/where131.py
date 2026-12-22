"""Stage 131: where on valid a library takes its bits.  No new network: two kept cells are read once more on valid (the
cell with the smaller library, or without one, and the cell with the bigger one), and the gain of each place is put in
buckets:

  * the page of valid the place stands in: how many pages read better, and how much of the whole gain the three and the
    ten pages with the largest gain hold.  A later version of a page that slipped into the library would show here as a
    gain that sits in a few pages;
  * the strict mask (strict131.py): the places whose context of 64 bytes only the foreign text knows;
  * with --old-memory and --new-memory: the places where the longest context met became longer, and the longest
    context met in the bigger memory.

    python where131.py --enwik8 PATH/enwik8 --old A.keep --new B.keep --strict data/strict/valid-copies.npy \
        --old-memory ../stage123/data/cache-foreign --new-memory data/cache-foreign-big
"""
import argparse
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage123"))
sys.path.insert(0, os.path.join(HERE, "..", "stage120"))
sys.path.insert(0, os.path.join(HERE, "..", "stage116"))
sys.path.insert(0, os.path.join(HERE, "..", "stage114"))
import cache114 as cache  # noqa: E402
import foreign123  # noqa: E402
import slow116  # noqa: E402
from cache114 import lm  # noqa: E402

LN2 = math.log(2)
SMALL = 1000  # pages with fewer places of valid are counted apart


def read(path, data):
    """The log-likelihood of every place of valid under a kept cell (as eval131.py reads it)."""
    k = torch.load(path, weights_only=False)
    stage = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(path))))  # STAGE/data/models/NAME.keep
    _, (lo, hi), _ = cache.layout(data, k["test"])
    closers = [p[1] for p in k["pairs"]]
    text = cache.Text(data[lo:hi])
    cache_dir = os.path.join(stage, k["cache"])
    if k.get("foreign"):
        model = foreign123.Reader(k["hidden"], closers=closers, experts=foreign123.EXPERTS,
                                  signals=foreign123.SIGNALS, size=k["size"], depth=k["depth"])
        memory = foreign123.Foreign(os.path.join(stage, k["foreign"]))
        lesson = foreign123.Lesson(text, foreign123.split_features(cache_dir, "valid", k["pairs"], memory, text))
        evaluate = foreign123.evaluate_stream
        del memory
    else:
        model = slow116.Reader(k["hidden"], closers=closers, experts=lm.EXPERTS, signals=lm.SIGNALS,
                               slow=k["slow"], size=k["size"])
        lesson = slow116.Lesson(text, slow116.split_features(cache_dir, "valid", k["pairs"]))
        evaluate = slow116.evaluate_stream
    model.load_state_dict(k["model"])
    model.eval()
    with torch.no_grad():
        r = evaluate(model, lesson, True)
    return r["ll"].double().numpy(), (lo, hi)


def pages_of(data, lo, hi):
    """The page of every place of data[lo:hi] (0 is the page under way at lo) and the titles of the pages."""
    starts, at = [], data.find(b"<page>", lo)
    while 0 <= at < hi:
        starts.append(at)
        at = data.find(b"<page>", at + 1)
    heads = [data.rfind(b"<page>", 0, lo)] + [s for s in starts if s > lo]
    titles = []
    for h in heads:
        a = data.find(b"<title>", h) + 7
        titles.append(data[a:data.find(b"</title>", a)].decode("utf-8", "replace"))
    page = np.searchsorted(np.array(heads[1:], np.int64), lo + np.arange(hi - lo), side="right")
    return page, titles


def longest(folder, text):
    """The longest order of the foreign memory met at every place, 0 if none (as cover131.py)."""
    top = np.zeros(text.n, np.int32)
    for k in foreign123.ORDERS:
        total, _, _ = cache.Memory.load(folder, "order-%d" % k).look(lm.context_of(text, k))
        top[np.asarray(total) > 0] = k
    return top


def line(name, where, old, new, whole):
    """One bucket: its share of the places, the bits of both cells there, its share of the whole gain."""
    if not where.any():
        return lm.log("  %-34s no places" % name)
    a, b = -old[where].mean() / LN2, -new[where].mean() / LN2
    lm.log("  %-34s %6.2f %% of places, bits %.4f -> %.4f (%+.2f %%), %6.2f %% of the gain" % (
        name, 100 * where.mean(), a, b, 100 * (b - a) / a, 100 * (new[where] - old[where]).sum() / whole))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enwik8", required=True)
    ap.add_argument("--old", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--strict", required=True)
    ap.add_argument("--old-memory")
    ap.add_argument("--new-memory")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    data = open(args.enwik8, "rb").read()
    old, (lo, hi) = read(args.old, data)
    new, span = read(args.new, data)
    assert span == (lo, hi) and len(old) == len(new) == hi - lo
    whole = (new - old).sum()  # the gain in nats, over all places
    a, b = -old.mean() / LN2, -new.mean() / LN2
    lm.log("WHERE131 %s against %s on valid: bits %.4f -> %.4f (%+.2f %%)" % (
        os.path.basename(args.new), os.path.basename(args.old), a, b, 100 * (b - a) / a))

    page, titles = pages_of(data, lo, hi)
    n = len(titles)
    places = np.bincount(page, minlength=n)
    gain = np.bincount(page, weights=new - old, minlength=n)  # nats saved on the page
    big = places >= SMALL
    order = np.argsort(-gain)
    lm.log("  pages: %d, of them %d with %d places or more; %d of these read better (%.1f %%), all pages: %d of %d" % (
        n, big.sum(), SMALL, (gain[big] > 0).sum(), 100 * (gain[big] > 0).mean(), (gain > 0).sum(), n))
    for top in (3, 10):
        lm.log("  the %d pages with the largest gain hold %.1f %% of the gain and %.1f %% of the places" % (
            top, 100 * gain[order[:top]].sum() / whole, 100 * places[order[:top]].sum() / len(old)))
    lm.log("  the %d largest pages hold %.1f %% of the gain and %.1f %% of the places" % (
        3, 100 * gain[np.argsort(-places)[:3]].sum() / whole, 100 * np.sort(places)[-3:].sum() / len(old)))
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
    line("only the foreign text knows (64)", strict, old, new, whole)
    line("the rest", ~strict, old, new, whole)

    if args.old_memory and args.new_memory:
        text = cache.Text(data[lo:hi])
        before, after = longest(args.old_memory, text), longest(args.new_memory, text)
        line("the context became longer", after > before, old, new, whole)
        line("the context is the same", after == before, old, new, whole)
        for k in (0,) + tuple(foreign123.ORDERS):
            line("longest in the bigger memory: %s" % ("none" if k == 0 else k), after == k, old, new, whole)


if __name__ == "__main__":
    main()
