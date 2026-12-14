"""Stage 114: the network and the gate read what each memory would say.

In the cell of stages 112-113 the memories reach the network only through the
gate, and the gate knows of each memory how often its context was met and how
many bytes followed it, but not which byte it expects.  So the network cannot
tell "the memory of order 16 is sure of 'e'" from "... sure of 'a'", and the
gate cannot see whether the network and a memory agree.  Here every memory
also says its guess for the next byte:

  * a memory of the corpus: the commonest byte after the context (of equal
    counts the smallest byte), read from the same table as its counts;
  * a memory of the document: the byte that followed the last earlier place
    of the same context in the document (the guess of the "match model" of
    the compressors of the PAQ family).

The guesses go into the LSTM with the byte read (a small embedding for each
memory; a memory with nothing to say gives a byte of its own), and the gate
also sees, for each memory, the log-probability that the network gives to
its guess.  The mixture is unchanged:
p(b) = g_0 p_net(b) + sum_i g_i count_i(context, b) / count_i(context).
Nothing of the byte to be predicted is seen: a guess is made from the bytes
before it, like the counts.
"""
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import cache114 as cache
from cache114 import lm

G, L = len(lm.GLOBAL), len(lm.LOCAL)
NONE = 256


def tops_of(mem):
    """The commonest follower of each context of a memory (of equal counts the smallest byte)."""
    distinct = np.asarray(mem.distinct).astype(np.int64)
    most = np.repeat(np.asarray(mem.most).astype(np.int64), distinct)
    cand = np.flatnonzero(np.asarray(mem.count).astype(np.int64) == most)
    del most
    ctx = np.repeat(np.arange(len(distinct), dtype=np.int64), distinct)[cand]
    first = cand[np.flatnonzero(np.diff(np.concatenate([[-1], ctx])) != 0)]
    assert len(first) == len(distinct)
    return (np.asarray(mem.pair)[first] & np.uint64(255)).astype(np.uint8)


def look_top(mem, top, z):
    q = z >> np.uint64(8)
    i = np.minimum(np.searchsorted(mem.context, q), len(mem.context) - 1)
    return np.where(np.asarray(mem.context[i]) == q, top[i], 0).astype(np.uint8)


def last_follower(z, split):
    """For each position, the byte that followed the last earlier place of the
    same context in the same document (0 if there is none; the memory of the
    document then has nothing to say)."""
    key = (z + split.doc.astype(np.uint64) * lm.MULT) >> np.uint64(8)
    order = np.argsort(key, kind="stable")
    ks = key[order]
    again = np.zeros(len(key), dtype=bool)
    again[1:] = ks[1:] == ks[:-1]
    out = np.zeros(len(key), dtype=np.uint8)
    out[order[1:][again[1:]]] = split.x[order[:-1][again[1:]]]
    return out


def features(view, pairs, folder):
    """cache114.features with the guesses of the memories (gt, lt)."""
    t = view.text
    f = cache.stack_features(t, pairs)
    gt, lt = np.zeros((t.n, G), dtype=np.uint8), np.zeros((t.n, L), dtype=np.uint8)
    halves = [t.half == h for h in (0, 1)]
    for k in list(dict.fromkeys(lm.GLOBAL + lm.LOCAL)):
        z = lm.context_of(t, k)
        if k in lm.GLOBAL:
            j = lm.GLOBAL.index(k)
            whole = cache.Memory.load(folder, "order-%s" % k)
            for mine in halves:
                sub = whole.without(z[mine], t.x[mine])
                f.set_global(j, sub, z[mine], t.x[mine], rows=mine)
                gt[mine, j] = look_top(sub, tops_of(sub), z[mine])
                del sub
            del whole
        if k in lm.LOCAL:
            j = lm.LOCAL.index(k)
            f.set_local(j, z, t)
            lt[:, j] = last_follower(z, t)
    g = cache.cut(f, view.skip, view.size)
    a, b = view.skip, view.skip + view.size
    g.gt, g.lt = gt[a:b].copy(), lt[a:b].copy()
    return g


def build(data, pairs, folder, test="standard", small=0.0):
    """The guesses for the valid and the test text, once (next to the cache of the memory)."""
    path = os.path.join(folder, "tops.json")
    if os.path.exists(path):
        return
    _, valid, test_range = cache.layout(data, test, small)
    splits = {"valid": cache.Text(data[valid[0]:valid[1]]), "test": cache.Text(data[test_range[0]:test_range[1]])}
    out = {name: (np.zeros((s.n, G), dtype=np.uint8), np.zeros((s.n, L), dtype=np.uint8)) for name, s in splits.items()}
    for k in list(dict.fromkeys(lm.GLOBAL + lm.LOCAL)):
        z = {name: lm.context_of(s, k) for name, s in splits.items()}
        if k in lm.GLOBAL:
            whole = cache.Memory.load(folder, "order-%s" % k)
            top = tops_of(whole)
            for name in splits:
                out[name][0][:, lm.GLOBAL.index(k)] = look_top(whole, top, z[name])
            del whole, top
        if k in lm.LOCAL:
            for name, s in splits.items():
                out[name][1][:, lm.LOCAL.index(k)] = last_follower(z[name], s)
        lm.log("  guesses: context %s done" % (k,))
    for name, (gt, lt) in out.items():
        np.save(os.path.join(folder, "%s.gt.npy" % name), gt)
        np.save(os.path.join(folder, "%s.lt.npy" % name), lt)
    json.dump(dict(version=1), open(path, "w"))


def split_features(folder, name, pairs):
    f = cache.split_features(folder, name, pairs)
    f.gt = np.load(os.path.join(folder, "%s.gt.npy" % name))
    f.lt = np.load(os.path.join(folder, "%s.lt.npy" % name))
    return f


class Lesson(lm.Lesson):
    def guesses(self, idx):
        f = self.f
        return torch.from_numpy(np.concatenate([f.gt[idx], f.lt[idx]], -1).astype(np.int64))


class Reader(lm.Reader):
    """lm113.Reader that also reads the guesses of the memories."""

    def __init__(self, hidden, closers=(), experts=0, signals=0, emb=64, gate=64, dropout=0.0, guess=4):
        super().__init__(hidden, closers, experts, signals, emb, gate, dropout)
        extra = 14 if self.kinds else 0
        self.guess = nn.Embedding(experts * (NONE + 1), guess)
        self.register_buffer("offset", torch.arange(experts, dtype=torch.long) * (NONE + 1))
        self.lstm = nn.LSTM(emb + extra + experts * guess, hidden, batch_first=True)
        self.gate = nn.Sequential(nn.Linear(hidden + signals + extra + experts, gate), nn.Tanh(),
                                  nn.Linear(gate, experts + 1))

    def forward(self, prev, state=None, stack=None, signals=None, have=None, guesses=None):
        e = self.emb(prev)
        parts = [e]
        if self.kinds:
            kind, depth, misfits = stack
            s = torch.cat([self.kind(kind), self.depth(depth.clamp(max=7)), self.misfit(misfits.clamp(max=2))], -1)
            parts.append(s)
        says = have[..., 1:]
        g_in = torch.where(says, guesses, torch.full_like(guesses, NONE))
        parts.append(self.guess(g_in + self.offset).flatten(-2))
        h, state = self.lstm(torch.cat(parts, -1), state)
        if self.dropout:
            h = F.dropout(h, self.dropout, self.training)
        logp = F.log_softmax(self.out(h), -1)
        agree = torch.where(says, logp.gather(-1, guesses).clamp(min=-16.0) / 8.0, torch.zeros_like(guesses, dtype=logp.dtype))
        g = [h, signals] + ([s] if self.kinds else []) + [agree]
        g = self.gate(torch.cat(g, -1))
        g = g.masked_fill(~have, float("-inf"))
        return logp, F.log_softmax(g, -1), state


def read(model, lesson, idx, state, dm=True, closers=None):
    """lm113.read for the Reader of this file (the cell with the stack and the memories)."""
    device = model.out.weight.device
    x, prev = lesson.x[idx].to(device), lesson.prev[idx].to(device)
    kinds = model.kinds
    stack = tuple(v.to(device) for v in lesson.stack(idx)) if kinds else None
    signals, have, shares, closing = (v if v is None else v.to(device) for v in lesson.experts(idx))
    guesses = lesson.guesses(idx).to(device)
    logp, logg, state = model(prev, state, stack, signals, have, guesses)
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
    """lm113.evaluate_stream with the read of this file."""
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
