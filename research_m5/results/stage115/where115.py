"""Stage 115: where the bits of a kept cell go, byte by byte, on valid (no learning).

Every byte of valid is put in one class of each of four splits, and the share of all bits in each class is printed:

  place:  outside a word (space, punctuation, markup), the first byte of a word, the second, the third and later;
          a word is a run of letters, digits and bytes >= 0x80
  kind:   text (links [[...]] included), or markup: inside <...>, {{...}}, &...; or a table line (| or {| first)
  word:   for bytes inside a word, how often the whole word occurs in the training text (0-90 MB):
          never, 1-9, 10-999, 1000 and more; bytes outside words are their own class
  seen:   for bytes inside a word, whether the whole word occurred earlier in the same article

    python where115.py --keep data/models/NAME.keep --enwik8 PATH
"""
import argparse
import collections
import math
import os
import re
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage114"))
import cache114 as cache  # noqa: E402
import dyneval115  # noqa: E402
import second114  # noqa: E402
from cache114 import lm  # noqa: E402

WORD = re.compile(rb"[A-Za-z0-9\x80-\xff]+")


def word_spans(text):
    for m in WORD.finditer(text):
        yield m.start(), m.end()


def markup_mask(text):
    mask = bytearray(len(text))
    for pat in (rb"<[^<>\n]{0,400}>", rb"\{\{[^{}]{0,2000}\}\}", rb"&[a-z#0-9]{1,8};"):
        for m in re.finditer(pat, text):
            mask[m.start():m.end()] = b"\x01" * (m.end() - m.start())
    for m in re.finditer(rb"(?m)^(\{\||\|)[^\n]*", text):
        mask[m.start():m.end()] = b"\x01" * (m.end() - m.start())
    return mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", required=True)
    ap.add_argument("--enwik8", required=True)
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    data = open(args.enwik8, "rb").read()
    model, k = dyneval115.load(args.keep)
    train_end, valid, _ = cache.layout(data, k["test"])
    lo, hi = valid
    text = data[lo:hi]
    lesson = second114.Lesson(cache.Text(text), second114.split_features(k["cache"], "valid", k["pairs"]))
    bits = (-dyneval115.dynamic(model, lesson, "adam", 0.0) / math.log(2)).numpy()
    n = len(bits)
    total = bits.sum()
    lm.log("WHERE %s valid %d bytes, %.4f bits a byte" % (os.path.basename(args.keep), n, total / n))

    counts = collections.Counter(m.group() for m in WORD.finditer(data[:train_end]))
    lm.log("  %d distinct words in the training text" % len(counts))

    place = ["outside"] * n
    word = ["outside"] * n
    seen = ["outside"] * n
    starts = [i for i in range(n) if text[i:i + 10] == b"<page>\n   "]
    article = [0] * n
    for a, b in zip(starts, starts[1:] + [n]):
        article[a:b] = [a] * (b - a)
    earlier = {}
    for a, b in word_spans(text):
        w = text[a:b]
        c = counts.get(w, 0)
        cls = "never" if c == 0 else "1-9" if c < 10 else "10-999" if c < 1000 else "1000+"
        art = article[a]
        s = "seen before" if earlier.get(w) == art else "first time"
        earlier[w] = art
        for i in range(a, min(b, n)):
            j = i - a
            place[i] = "first" if j == 0 else "second" if j == 1 else "third+"
            word[i] = cls
            seen[i] = s
    mask = markup_mask(text)
    kind = ["markup" if mask[i] else "text" for i in range(n)]

    for title, classes in (("place", place), ("kind", kind), ("word", word), ("seen", seen)):
        lm.log("  %s:" % title)
        by = collections.defaultdict(lambda: [0, 0.0])
        for c, x in zip(classes, bits):
            by[c][0] += 1
            by[c][1] += x
        for c, (m, s) in sorted(by.items(), key=lambda kv: -kv[1][1]):
            lm.log("    %-12s bytes %5.1f %%  bits %5.1f %%  %.3f bits a byte" % (c, 100 * m / n, 100 * s / total, s / m))
    # the two that matter together: place by word frequency
    lm.log("  place x word (share of all bits, bits a byte):")
    by = collections.defaultdict(lambda: [0, 0.0])
    for p, w, x in zip(place, word, bits):
        by[(p, w)][0] += 1
        by[(p, w)][1] += x
    for (p, w), (m, s) in sorted(by.items(), key=lambda kv: -kv[1][1]):
        lm.log("    %-8s %-8s bytes %5.1f %%  bits %5.1f %%  %.3f" % (p, w, 100 * m / n, 100 * s / total, s / m))


if __name__ == "__main__":
    main()
