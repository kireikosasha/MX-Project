"""Stage 114: every memory also says its second guess, and both guesses go straight to the output.

The cell of ahead114.py with --guesses 3 ("lift"): the guess of each memory goes into the LSTM and is also added,
with a learned weight a_i = W [h, signals] + c, to the logit of the guessed byte before the softmax of the
network.  Here each memory also says a second guess, which goes the same two ways (its own embedding in the LSTM
and its own weight in the logits):

  * a memory of the corpus: the second commonest byte after the context (of equal counts the smallest byte;
    nothing if only one byte ever followed the context);
  * a memory of the document: the byte that followed the last-but-one earlier place of the same context in the
    document (nothing if the context was met only once before).

The first guesses and everything else are those of --guesses 3; the gate still compares the network only with
the first guesses.  Nothing of the byte to be predicted is seen.

    rotate114t.py --guesses 5
"""
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import ahead114
import cache114 as cache
import tops114 as tops
from cache114 import lm

G, L = tops.G, tops.L
NONE = tops.NONE


def _firsts(cand, ctx):
    c = ctx[cand]
    return cand[np.flatnonzero(np.diff(np.concatenate([[-1], c])) != 0)]


def tops2_of(mem):
    """The commonest and the second commonest follower of each context (of equal counts the smallest byte;
    -1 as the second of a context with one follower)."""
    distinct = np.asarray(mem.distinct).astype(np.int64)
    count = np.asarray(mem.count).astype(np.int32)
    ctx = np.repeat(np.arange(len(distinct), dtype=np.int32), distinct)
    i1 = _firsts(np.flatnonzero(count == np.repeat(np.asarray(mem.most).astype(np.int32), distinct)), ctx)
    assert len(i1) == len(distinct)
    count[i1] = -1
    m2 = np.maximum.reduceat(count, np.asarray(mem.first).astype(np.int64))
    i2 = _firsts(np.flatnonzero(count == np.repeat(m2, distinct)), ctx)
    assert len(i2) == len(distinct)
    del count, ctx
    pair = np.asarray(mem.pair)
    top1 = (pair[i1] & np.uint64(255)).astype(np.uint8)
    top2 = np.where(distinct >= 2, (pair[i2] & np.uint64(255)).astype(np.int16), -1).astype(np.int16)
    return top1, top2


def look_second(mem, top2, z):
    q = z >> np.uint64(8)
    i = np.minimum(np.searchsorted(mem.context, q), len(mem.context) - 1)
    return np.where(np.asarray(mem.context[i]) == q, top2[i], -1).astype(np.int16)


def second_local(z, split):
    """The byte after the last-but-one earlier place of the same context in the document (-1 if none)."""
    prev = ahead114.previous(z, split)
    p2 = np.where(prev >= 0, prev[np.maximum(prev, 0)], -1)
    return np.where(p2 >= 0, split.x[np.maximum(p2, 0)].astype(np.int16), -1).astype(np.int16)


def features(view, pairs, folder):
    """tops114.features with the second guesses (g2: the memories of the corpus, then those of the document)."""
    t = view.text
    f = cache.stack_features(t, pairs)
    gt, lt = np.zeros((t.n, G), dtype=np.uint8), np.zeros((t.n, L), dtype=np.uint8)
    g2 = np.full((t.n, G + L), -1, dtype=np.int16)
    halves = [t.half == h for h in (0, 1)]
    for k in list(dict.fromkeys(lm.GLOBAL + lm.LOCAL)):
        z = lm.context_of(t, k)
        if k in lm.GLOBAL:
            j = lm.GLOBAL.index(k)
            whole = cache.Memory.load(folder, "order-%s" % k)
            for mine in halves:
                sub = whole.without(z[mine], t.x[mine])
                f.set_global(j, sub, z[mine], t.x[mine], rows=mine)
                top1, top2 = tops2_of(sub)
                gt[mine, j] = tops.look_top(sub, top1, z[mine])
                g2[mine, j] = look_second(sub, top2, z[mine])
                del sub, top1, top2
            del whole
        if k in lm.LOCAL:
            j = lm.LOCAL.index(k)
            f.set_local(j, z, t)
            lt[:, j] = tops.last_follower(z, t)
            g2[:, G + j] = second_local(z, t)
    g = cache.cut(f, view.skip, view.size)
    a, b = view.skip, view.skip + view.size
    g.gt, g.lt, g.g2 = gt[a:b].copy(), lt[a:b].copy(), g2[a:b].copy()
    return g


def build(data, pairs, folder, test="standard", small=0.0):
    """The second guesses for the valid and the test text, once (the first ones are made by tops114.build)."""
    path = os.path.join(folder, "second.json")
    if os.path.exists(path):
        return
    _, valid, test_range = cache.layout(data, test, small)
    splits = {"valid": cache.Text(data[valid[0]:valid[1]]), "test": cache.Text(data[test_range[0]:test_range[1]])}
    out = {name: np.full((s.n, G + L), -1, dtype=np.int16) for name, s in splits.items()}
    for k in list(dict.fromkeys(lm.GLOBAL + lm.LOCAL)):
        z = {name: lm.context_of(s, k) for name, s in splits.items()}
        if k in lm.GLOBAL:
            whole = cache.Memory.load(folder, "order-%s" % k)
            _, top2 = tops2_of(whole)
            for name in splits:
                out[name][:, lm.GLOBAL.index(k)] = look_second(whole, top2, z[name])
            del whole, top2
        if k in lm.LOCAL:
            for name, s in splits.items():
                out[name][:, G + lm.LOCAL.index(k)] = second_local(z[name], s)
        lm.log("  second guesses: context %s done" % (k,))
    for name, g2 in out.items():
        np.save(os.path.join(folder, "%s.g2.npy" % name), g2)
    json.dump(dict(version=1), open(path, "w"))


def split_features(folder, name, pairs):
    f = tops.split_features(folder, name, pairs)
    f.g2 = np.load(os.path.join(folder, "%s.g2.npy" % name))
    return f


class Lesson(tops.Lesson):
    def second(self, idx):
        return torch.from_numpy(self.f.g2[idx].astype(np.int64))


class Reader(tops.Reader):
    """The Reader of ahead114.py with --guesses 3 ("lift") and the second guesses."""

    def __init__(self, hidden, closers=(), experts=0, signals=0, emb=64, gate=64, dropout=0.0, guess=4):
        super().__init__(hidden, closers, experts, signals, emb, gate, dropout, guess)
        extra = 14 if self.kinds else 0
        n = 2 * experts
        self.guess = nn.Embedding(n * (NONE + 1), guess)
        self.register_buffer("offset", torch.arange(n, dtype=torch.long) * (NONE + 1))
        self.lstm = nn.LSTM(emb + extra + n * guess, hidden, batch_first=True)
        self.lift = nn.Linear(hidden + signals, n)
        nn.init.zeros_(self.lift.weight)
        nn.init.zeros_(self.lift.bias)

    def forward(self, prev, state=None, stack=None, signals=None, have=None, guesses=None, second=None):
        e = self.emb(prev)
        parts = [e]
        if self.kinds:
            kind, depth, misfits = stack
            s = torch.cat([self.kind(kind), self.depth(depth.clamp(max=7)), self.misfit(misfits.clamp(max=2))], -1)
            parts.append(s)
        says, says2 = have[..., 1:], second >= 0
        second = second.clamp(min=0)
        g_in = torch.cat([torch.where(says, guesses, torch.full_like(guesses, NONE)),
                          torch.where(says2, second, torch.full_like(second, NONE))], -1)
        parts.append(self.guess(g_in + self.offset).flatten(-2))
        h, state = self.lstm(torch.cat(parts, -1), state)
        if self.dropout:
            h = F.dropout(h, self.dropout, self.training)
        a = self.lift(torch.cat([h, signals], -1))
        n = guesses.shape[-1]
        logits = self.out(h).scatter_add(-1, guesses, torch.where(says, a[..., :n], torch.zeros_like(a[..., :n])))
        logits = logits.scatter_add(-1, second, torch.where(says2, a[..., n:], torch.zeros_like(a[..., n:])))
        logp = F.log_softmax(logits, -1)
        agree = torch.where(says, logp.gather(-1, guesses).clamp(min=-16.0) / 8.0, torch.zeros_like(guesses, dtype=logp.dtype))
        g = [h, signals] + ([s] if self.kinds else []) + [agree]
        g = self.gate(torch.cat(g, -1))
        g = g.masked_fill(~have, float("-inf"))
        return logp, F.log_softmax(g, -1), state


def read(model, lesson, idx, state, dm=True, closers=None):
    """tops114.read for the Reader of this file."""
    device = model.out.weight.device
    x, prev = lesson.x[idx].to(device), lesson.prev[idx].to(device)
    kinds = model.kinds
    stack = tuple(v.to(device) for v in lesson.stack(idx)) if kinds else None
    signals, have, shares, closing = (v if v is None else v.to(device) for v in lesson.experts(idx))
    guesses, second = lesson.guesses(idx).to(device), lesson.second(idx).to(device)
    logp, logg, state = model(prev, state, stack, signals, have, guesses, second)
    g = torch.exp(logg)
    p = g[..., 0] * torch.exp(logp.gather(-1, x[..., None])[..., 0]) + (g[..., 1:] * shares).sum(-1)
    close = None
    if kinds and model.decides:
        close = g[..., :1] * torch.exp(logp[..., model.closers]) + (g[..., 1:, None] * closing).sum(-2)
        kind, _, misfits = stack
        misfit = kind[..., None] != torch.arange(1, kinds + 1, device=device)
        price = torch.sigmoid(model.price)[misfits.clamp(max=2)]
        rest = 1 - (1 - price) * (close * misfit).sum(-1)
        mine = ((x[..., None] == model.closers) & misfit).any(-1)
        p = p * torch.where(mine, price, torch.ones_like(price)) / rest
        close = close * torch.where(misfit, price[..., None], torch.ones_like(close)) / rest[..., None]
    return torch.log(p.clamp_min(1e-30)), close, state


@torch.no_grad()
def evaluate_stream(model, lesson, dm=True, streams=16, steps=256, warm=2048, closers=None):
    model.eval()
    part = -(-lesson.n // streams)
    idx_all = torch.arange(streams)[:, None] * part - warm + torch.arange(part + warm)[None, :]
    ok_all = (idx_all >= 0) & (idx_all < lesson.n) & (torch.arange(part + warm)[None, :] >= warm)
    idx_all = idx_all.clamp(0, lesson.n - 1)
    ll_all = torch.zeros(lesson.n)
    state = None
    for s in range(0, part + warm, steps):
        idx, ok = idx_all[:, s:s + steps], ok_all[:, s:s + steps]
        ll, _, state = read(model, lesson, idx, state)
        ll_all[idx[ok]] = ll.cpu()[ok]
    model.train()
    return dict(bits=-ll_all.mean().item() / lm.math.log(2), ll=ll_all)
