"""Checks of point151.py on the dev text: what the new numbers say for a few words, and that the numbers of a point
do not change when every byte from the point on is replaced."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = ["check", "--shape", "--sentence", "--vectors", os.path.join(HERE, "data", "vectors.npz")]
sys.path.insert(0, HERE)
import point151 as T  # noqa: E402
from point151 import P  # noqa: E402

R = os.path.join(HERE, "..")
points = P.states144.load(R + "/stage145/data/states/squad-valid")
words = P.Words(points, P.counts_of(R + "/stage146/data/word-counts.npz"))
x = np.asarray(points.x)
w = points.words
shape, first, last = T.table_of(x, points.at[w], points.run[w], words.id)
names = ["alldig", "hasdig", "year", "cap", "allcap", "len", "bound", "prevcap", "prevdig", "prevart", "prevprep",
         "quote", "stopafter", "function", "nextcap", "nextdig"]
lo = int(np.searchsorted(points.at[w], 600))
for i in range(lo, lo + 60):
    a, r = int(points.at[w[i]]), int(points.run[w[i]])
    on = [n for n, v in zip(names, shape[i]) if v > 0 and n != "len"]
    print("%-14s sentence %d..%d  %s" % (bytes(x[a:a + r]).decode("utf-8", "replace"), first[i] - lo, last[i] - lo, " ".join(on)))
print("mean of every number:", " ".join("%s %.3f" % (n, v) for n, v in zip(names, shape.mean(0))))
print("words in a sentence, the mean: %.1f" % (last - first + 1).mean())

# the numbers of a point must not see the point or anything after it
rng = np.random.default_rng(0)
wordy = np.flatnonzero((points.run >= 1) & (points.before > 300))
worst = 0.0
for pt in rng.choice(wordy, 30, replace=False):
    pts = np.array([pt])
    f0 = T.extra(points, words, pts)
    x2 = x.copy()
    cut = int(points.at[pt])
    x2[cut:] = rng.integers(32, 127, len(x2) - cut).astype(np.uint8)
    # the words before the point stand where they stood; their table is made again from the changed text
    nb = int(points.before[pt])
    s2, f2, l2 = T.table_of(x2, points.at[w][:nb], points.run[w][:nb], words.id[:nb])

    class W2:
        pass
    w2 = W2()
    w2.id, w2.rare, w2.line = words.id, words.rare, words.line
    # the numbers of the words from the point on are made again from the changed text
    after = np.flatnonzero(points.at[w] >= cut)
    w2.id = words.id.copy()
    w2.id[after] = P.word_ids(x2, points.at[w][after], points.run[w][after])
    pad = lambda v, fill: np.concatenate([v, np.full((len(w) - nb,) + v.shape[1:], fill, v.dtype)])
    w2.shape151, w2.first151, w2.last151 = pad(s2, 0), pad(f2, 0), pad(l2, len(w) - 1)
    f1 = T.extra(points, w2, pts)
    worst = max(worst, float(np.abs(f0 - f1).max()))
print("the numbers of 30 points with every byte from the point on replaced: the greatest change %.2e" % worst)
f = T.extra(points, words, np.array(sorted(rng.choice(wordy, 256, replace=False))))
v = f[:, :, T.KS + T.KT:]
print("the vectors: %d numbers a candidate; candidates with a vector %.1f %%; the cosines with the first words of the "
      "line: mean %.3f, greatest %.3f" % (v.shape[-1], 100 * v[:, :, T.VD].mean(), v[:, :, T.VD + 1:].mean(), v[:, :, T.VD + 1:].max()))
