"""A trial after stage 149 (its bar is in README): trial152/point152.py with the length of a vector as an argument,
so that the second reading (stage148/point148.py, unchanged) gets vectors of words that were not counted here (the
public GloVe vectors put into the same form by glove154.py).  With --ask N every word of the run that is read again
looks through the vectors at the first N words of the line of the point (the question).

    python point154.py --vectors FILE --numbers 100 [--ask N] teach ...   (the arguments of point148.py teach)
"""
import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(R, "stage148"))
import point148 as Q  # noqa: E402
from point148 import P  # noqa: E402


def flag(name, cast, default):
    if name in sys.argv:
        i = sys.argv.index(name)
        value = cast(sys.argv[i + 1])
        del sys.argv[i:i + 2]
        return value
    return default


VEC = flag("--vectors", str, None)
ASK = flag("--ask", int, 0)
PD = flag("--vd", int, 32)
VD = flag("--numbers", int, 64)  # the numbers of a vector
TAB = {}


def table():
    """The vectors, each of length one; the last row (no vector) is zeros."""
    if "vec" not in TAB:
        k = np.load(VEC)
        vec = k["vec"].astype(np.float32)
        assert vec.shape[1] == VD
        TAB["ids"] = k["ids"]
        TAB["vec"] = np.concatenate([vec / np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-6),
                                     np.zeros((1, VD), np.float32)])
    return TAB["ids"], TAB["vec"]


def rows_of(words):
    """For every word of a text: the row of its vector (the last row if it has none)."""
    if not hasattr(words, "vrow152"):
        ids, vec = table()
        order = np.argsort(ids)
        pos = np.minimum(np.searchsorted(ids[order], words.id), len(ids) - 1)
        words.vrow152 = np.where(ids[order][pos] == words.id, order[pos], len(ids))
    return words.vrow152


class Again(Q.Again):
    """The second reading of stage 148 with the vectors of the words."""

    def __init__(self, dim, nf, state, width=48, hidden=64, kd=48, qd=32, fd=16, layers=1, raw=False, attend=0,
                 vd=None, ask=None):
        super().__init__(dim, nf, state, width, hidden, kd, qd, fd, layers, raw, attend)
        vd, ask = PD if vd is None else vd, ASK if ask is None else ask
        self.shape.update(vd=vd, ask=ask)
        self.vd, self.ask = vd, ask
        self.vp = nn.Linear(VD, vd)
        gin = self.gru.input_size + vd + 1 + (2 * vd + 2 if ask else 0)
        self.gru = nn.GRU(gin, hidden, num_layers=layers, batch_first=True, bidirectional=True)

    def forward(self, keys, feats, asked, scores, there, line=None, line_on=None, vw=None, vl=None, vl_on=None):
        """As point148.Again.forward, and vw [A, W, VD]: the vectors of the words of the run (zeros: none); vl
        [A, L, VD], vl_on [A, L]: the vectors of the first words of the line of the point."""
        on = there.float()[..., None]
        k = torch.tanh(self.kp(keys))
        parts = [k, torch.tanh(self.qp(asked))[:, None, :].expand(-1, keys.shape[1], -1), torch.tanh(self.fp(feats)),
                 (scores.clamp(min=-20.0) / 10.0)[..., None], on]
        if self.attend:
            l = torch.tanh(self.lp(line))
            sim = (k @ l.transpose(1, 2) / math.sqrt(self.kd)).masked_fill(~line_on[:, None, :], -1e9)
            has = line_on.any(1).float()[:, None, None]
            got = (torch.softmax(sim, -1) @ l) * has
            parts += [got, k * got, sim.max(-1, keepdim=True).values.clamp(min=-20.0) * has]
        known = (vw.abs().sum(-1, keepdim=True) > 0).float()
        a = torch.tanh(self.vp(vw)) * known
        parts += [a, known]
        if self.ask:  # every word of the run looks at the words of the question through the counted vectors
            lon = vl_on & (vl.abs().sum(-1) > 0)
            b = torch.tanh(self.vp(vl)) * lon.float()[..., None]
            sim = (a @ b.transpose(1, 2) / math.sqrt(self.vd)).masked_fill(~lon[:, None, :], -1e9)
            has = lon.any(1).float()[:, None, None]
            got = (torch.softmax(sim, -1) @ b) * has
            cos = (vw @ vl.transpose(1, 2)).masked_fill(~lon[:, None, :], -1.0)  # no weights: the cosine itself
            parts += [got, a * got, sim.max(-1, keepdim=True).values.clamp(min=-20.0) * has,
                      cos.max(-1, keepdim=True).values * has]
        x = torch.cat(parts, -1) * on
        h = self.gru(x.flip(1))[0].flip(1)
        pooled = (h * on).sum(1) / on.sum(1).clamp(min=1.0)
        return self.out(h).squeeze(-1) * on.squeeze(-1), self.none(pooled).squeeze(-1)


def second_reading(again, text, sel):
    """As point148.second_reading, with the vectors of the words of the run and of the line."""
    points, cache, keys, words = text[:4]
    idx = torch.from_numpy(cache["idx"][sel].astype(np.int64))
    s = torch.from_numpy(cache["s"][sel])
    none = torch.from_numpy(cache["none"][sel])
    there = torch.from_numpy(cache["there"][sel])
    first = F.log_softmax(torch.cat([none[:, None], s], 1), -1)
    w = cache["words"][sel].astype(np.int64)
    given = torch.from_numpy(Q.raw_states(points, w)) if again.raw else keys[torch.from_numpy(w)]
    line, line_on = None, None
    if again.attend:
        line, line_on = (torch.from_numpy(a) for a in Q.line_states(points, words, cache["pts"][sel], again.attend))
    rows, vec = rows_of(words), table()[1]
    last = max(len(rows) - 1, 0)
    vw = torch.from_numpy(vec[rows[np.clip(w, 0, last)]])
    vl, vl_on = None, None
    if again.ask:
        pts = cache["pts"][sel]
        lw = words.line[pts][:, None] + np.arange(again.ask)[None, :]
        lon = lw < points.before[pts][:, None]  # only the words of the line that stand before the point
        vl = torch.from_numpy(vec[rows[np.clip(lw, 0, last)]] * lon[..., None])
        vl_on = torch.from_numpy(lon)
    more, dnone = again(given, torch.from_numpy(cache["feats"][sel].astype(np.float32)),
                        torch.from_numpy(cache["asked"][sel]), first[:, 1:].gather(1, idx), there.gather(1, idx),
                        line, line_on, vw, vl, vl_on)
    return F.log_softmax(torch.cat([(none + dnone)[:, None], s.scatter_add(1, idx, more)], 1), -1)


if __name__ == "__main__":
    assert VEC, "--vectors FILE"
    Q.Again, Q.second_reading = Again, second_reading
    print("POINT154: the second reading gets the vectors of the words (%s, %d numbers a word, put into %d%s)" % (
        os.path.basename(VEC), VD, PD, "; every word looks at %d words of the line" % ASK if ASK else ""), flush=True)
    Q.main()
