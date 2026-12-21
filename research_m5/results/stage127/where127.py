"""Stage 127: where on the test the encyclopedia takes its bits.  No new network: the two kept cells of stage 124 (the
cell with the foreign memory and the same cell without it, 33 epochs each, seed 0) are read once more on the standard
test, and the bits of each place are put in buckets:

  * the kind of the byte: the first byte of a word (a letter or digit after anything else), the rest of a word, a
    space, anything else (punctuation, markup, line ends);
  * the longest context of the foreign memory that was met at that place (none, 8, 12, 16, 24 or 32 bytes);
  * names and numbers: the first byte of a word in capitals, of a word in lower case, a digit, anything else;
  * with and without the places in long verbatim copies of the foreign text (mask124.py).

For each bucket: its share of the places, the bits of both cells, and its share of the whole gain.  The questions and
the expectation are in README (stage 127), written before the run.

    python where127.py --enwik8 PATH/enwik8 --with A.keep --without B.keep --mask ../stage124/data/test-copies.npy
"""
import argparse
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
S124 = os.path.join(HERE, "..", "stage124")
for stage in ("stage123", "stage116", "stage114"):
    sys.path.insert(0, os.path.join(HERE, "..", stage))
import cache114 as cache  # noqa: E402
import foreign123  # noqa: E402
import slow116  # noqa: E402
from cache114 import lm  # noqa: E402

KINDS = ("word start", "word rest", "space", "other")
FACTS = ("Capital start", "lower start", "digit", "rest")
TOPS = ("none", "8", "12", "16", "24", "32")
LN2 = math.log(2)


def kinds_of(raw):
    """0 the first byte of a word, 1 the rest of a word, 2 a space, 3 anything else."""
    x = np.frombuffer(raw, np.uint8)
    alnum = np.zeros(256, bool)
    for a, b in ((48, 57), (65, 90), (97, 122)):
        alnum[a:b + 1] = True
    alnum[128:] = True  # the bytes of UTF-8 letters
    w = alnum[x]
    before = np.concatenate([[False], w[:-1]])
    out = np.full(len(x), 3, np.int8)
    out[x == 32] = 2
    out[w & ~before] = 0
    out[w & before] = 1
    return out


def facts_of(raw, kinds):
    """0 the first byte of a word that is a capital letter (names, places), 1 the first byte of a word in lower case,
    2 any digit (dates, numbers), 3 anything else."""
    x = np.frombuffer(raw, np.uint8)
    out = np.full(len(x), 3, np.int8)
    start = kinds == 0
    out[start & (x >= 65) & (x <= 90)] = 0
    out[start & (x >= 97) & (x <= 122)] = 1
    out[(x >= 48) & (x <= 57)] = 2
    return out


def read(path, data, lo, hi):
    """The log-likelihood of each byte of the test and, for the cell with the foreign memory, the longest context of
    that memory met at each place (0 none, 1.. the index of the order + 1)."""
    k = torch.load(path, weights_only=False)
    closers = [p[1] for p in k["pairs"]]
    text = cache.Text(data[lo:hi])
    cache_dir = os.path.join(S124, k["cache"])
    top = None
    if k.get("foreign"):
        model = foreign123.Reader(k["hidden"], closers=closers, experts=foreign123.EXPERTS,
                                  signals=foreign123.SIGNALS, size=k["size"], depth=k["depth"])
        memory = foreign123.Foreign(os.path.join(S124, k["foreign"]))
        feats = foreign123.split_features(cache_dir, "test", k["pairs"], memory, text)
        lesson = foreign123.Lesson(text, feats)
        met = np.asarray(feats.fn) > 0
        top = np.zeros(len(met), np.int8)
        for j in range(met.shape[1]):
            top[met[:, j]] = j + 1
        evaluate = foreign123.evaluate_stream
    else:
        model = slow116.Reader(k["hidden"], closers=closers, experts=lm.EXPERTS, signals=lm.SIGNALS, slow=k["slow"],
                               size=k["size"])
        feats = slow116.split_features(cache_dir, "test", k["pairs"])
        lesson = slow116.Lesson(text, feats)
        evaluate = slow116.evaluate_stream
    model.load_state_dict(k["model"])
    model.eval()
    with torch.no_grad():
        r = evaluate(model, lesson, True)
    lm.log("  %s: test %.4f" % (os.path.basename(path), r["bits"]))
    return r["ll"].double().numpy(), top


def table(title, keys, names, a, b, keep):
    """Bits of the cell with (a) and without (b) the encyclopedia by bucket, over the places in keep."""
    n = keep.sum()
    gain = (b[keep] - a[keep]).sum()
    lm.log(title)
    lm.log("  %-12s %7s %9s %9s %8s %9s" % ("bucket", "places", "without", "with", "gain", "of gain"))
    for i, name in enumerate(names):
        m = keep & (keys == i)
        if not m.any():
            continue
        lm.log("  %-12s %6.2f%% %9.4f %9.4f %7.2f%% %8.1f%%" % (
            name, 100 * m.sum() / n, b[m].mean(), a[m].mean(), 100 * (1 - a[m].mean() / b[m].mean()),
            100 * (b[m] - a[m]).sum() / gain))
    lm.log("  %-12s %6.2f%% %9.4f %9.4f %7.2f%%" % ("all", 100.0, b[keep].mean(), a[keep].mean(),
                                                   100 * (1 - a[keep].mean() / b[keep].mean())))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enwik8", required=True)
    ap.add_argument("--with", dest="with_", required=True, help="the kept cell with the foreign memory")
    ap.add_argument("--without", required=True, help="the kept cell without it")
    ap.add_argument("--mask", required=True, help="the places of the test in long copies (mask124.py)")
    ap.add_argument("--save", default="", help="where to keep the bits of each place (npz)")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    data = open(args.enwik8, "rb").read()
    _, _, (lo, hi) = cache.layout(data, "standard")
    mask = np.load(args.mask)
    assert len(mask) == hi - lo, "the mask is not of the test"
    kinds = kinds_of(data[lo:hi])
    facts = facts_of(data[lo:hi], kinds)
    ll_with, top = read(args.with_, data, lo, hi)
    ll_without, _ = read(args.without, data, lo, hi)
    a, b = -ll_with / LN2, -ll_without / LN2
    if args.save:
        np.savez_compressed(args.save, with_=a.astype(np.float32), without=b.astype(np.float32), top=top,
                            kinds=kinds, mask=mask)
    everywhere = np.ones(len(a), bool)
    for title, keep in (("all places of the test", everywhere), ("without the long copies", ~mask)):
        table("WHERE127 %s, by the kind of byte" % title, kinds, KINDS, a, b, keep)
        table("WHERE127 %s, by the longest foreign context met" % title, top, TOPS, a, b, keep)
        table("WHERE127 %s, names and numbers" % title, facts, FACTS, a, b, keep)
    words = kinds == 0
    table("WHERE127 the first bytes of words, by the longest foreign context met", top, TOPS, a, b, words)
    lm.log("where127 done")


if __name__ == "__main__":
    main()
