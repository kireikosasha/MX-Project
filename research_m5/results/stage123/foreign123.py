"""Stage 123: the cell of stage 116 with the foreign memory of stage 122 built in.

Stage 122 found that a memory counted, without any weight, over 900 MB of Wikipedia that the reader never saw (enwik9
beyond enwik8) takes 2.42 % of the bits of a ready cell when mixed with it from outside (1.72 % without long verbatim
copies).  Here it goes into the cell the way the cell's own memory of the corpus does: each order k of the foreign
memory (the last 8, 12, 16, 24 or 32 bytes; build123.py) is one more expert, which

  * gives the gate the share of the true byte (and of each closing byte, for the stack),
  * tells the gate whether its context was met, log of times met, log of different followers and the share of its
    commonest follower (the four signals of a memory of the corpus),
  * says its commonest and its second commonest follower, which go into the LSTM through their own embeddings and to
    the logits through their own learned weights (second114: the guesses and the lift).

The network is that of stage 116 (deep120 with --depth 2: the byte LSTM and a second LSTM at every byte); it only has
more experts and signals.  Nothing of the byte to be predicted is seen: the foreign text is not enwik8.
"""
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage120"))
sys.path.insert(0, os.path.join(HERE, "..", "stage116"))
sys.path.insert(0, os.path.join(HERE, "..", "stage114"))
import cache114 as cache  # noqa: E402
import deep120  # noqa: E402
import second114  # noqa: E402
import tops114 as tops  # noqa: E402
from cache114 import lm  # noqa: E402

ORDERS = (8, 12, 16, 24, 32)
F = len(ORDERS)
EXPERTS = lm.EXPERTS + F
SIGNALS = lm.SIGNALS + 4 * F
ARRAYS = ("fp", "fn", "fd", "fm", "fc", "ft", "f2")


class Foreign:
    """The tables of the foreign memory (memory-mapped, as the memory of the corpus)."""

    def __init__(self, folder):
        self.mems = {k: cache.Memory.load(folder, "order-%d" % k) for k in ORDERS}
        self.top1 = {k: np.load(os.path.join(folder, "order-%d.top1.npy" % k)) for k in ORDERS}
        self.top2 = {k: np.load(os.path.join(folder, "order-%d.top2.npy" % k)) for k in ORDERS}

    def features(self, t, closers):
        """What the foreign memory says at every place of the split t."""
        n = t.n
        out = dict(fp=np.zeros((n, F), np.float16), fn=np.zeros((n, F), np.float16),
                   fd=np.zeros((n, F), np.float16), fm=np.zeros((n, F), np.float16),
                   fc=np.zeros((n, F, len(closers)), np.float16), ft=np.zeros((n, F), np.uint8),
                   f2=np.full((n, F), -1, np.int16))
        for j, k in enumerate(ORDERS):
            z = lm.context_of(t, k)
            mem = self.mems[k]
            total, distinct, most = mem.look(z)
            out["fp"][:, j] = lm.share(mem.follow(z, t.x), total)
            out["fn"][:, j] = np.log1p(total) / 8.0
            out["fd"][:, j] = np.log1p(distinct) / 4.0
            out["fm"][:, j] = lm.share(most, total)
            for c, byte in enumerate(closers):
                out["fc"][:, j, c] = lm.share(mem.follow(z, np.full(n, byte, dtype=np.uint8)), total)
            out["ft"][:, j] = tops.look_top(mem, self.top1[k], z)
            out["f2"][:, j] = second114.look_second(mem, self.top2[k], z)
            del z, total, distinct, most
        return out


def attach(f, extra, a=0, b=None):
    for name in ARRAYS:
        setattr(f, name, extra[name][a:b])
    return f


def features(view, pairs, folder, foreign):
    f = second114.features(view, pairs, folder)
    extra = foreign.features(view.text, [p[1] for p in pairs])
    return attach(f, extra, view.skip, view.skip + view.size)


def split_features(folder, name, pairs, foreign, text):
    f = second114.split_features(folder, name, pairs)
    return attach(f, foreign.features(text, [p[1] for p in pairs]))


class Lesson(second114.Lesson):
    def experts(self, idx):
        signals, have, shares, closing = super().experts(idx)
        f = self.f
        fn, fd, fm, fp = (torch.from_numpy(getattr(f, a)[idx].astype(np.float32)) for a in ("fn", "fd", "fm", "fp"))
        hf = fn > 0
        fn, fd, fm, fp = (torch.where(hf, a, torch.zeros_like(a)) for a in (fn, fd, fm, fp))
        signals = torch.cat([signals, hf.float(), fn, fd, fm], -1)
        have = torch.cat([have, hf], -1)
        shares = torch.cat([shares, fp], -1)
        if closing is not None:
            fc = torch.from_numpy(f.fc[idx].astype(np.float32)) * hf[..., None]
            closing = torch.cat([closing, fc], -2)
        return signals, have, shares, closing

    def guesses(self, idx):
        return torch.cat([super().guesses(idx), torch.from_numpy(self.f.ft[idx].astype(np.int64))], -1)

    def second(self, idx):
        return torch.cat([super().second(idx), torch.from_numpy(self.f.f2[idx].astype(np.int64))], -1)


Reader = deep120.Reader
read, evaluate_stream = deep120.read, deep120.evaluate_stream
