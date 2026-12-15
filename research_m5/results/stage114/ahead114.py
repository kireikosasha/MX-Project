"""Stage 114: the memory of the document also says what came after.

The guess of a memory of the document (tops114.py) is the byte that followed
the last earlier place of the same context in the document: the guess of the
"match model" of the compressors of the PAQ family.  That place says more
than one byte: the bytes after it are the continuation that the text took
last time, and a word half written often goes on the same way.  Here the
memories of the document of orders AHEAD also give the next three bytes of
that continuation (bytes 2, 3 and 4 after the context), to the LSTM only
(the gate compares the network with the next byte, not with later ones).
Only bytes already read are given: a continuation that would reach the
present byte or beyond it is cut there (the byte is then "nothing to say").

A second change is tried beside it.  The guesses reach the output of the
network only through the LSTM: to raise the byte guessed by a memory, the
network has to learn for each of the 256 bytes the way from its embedding
to its output.  Here the guess also goes straight to the output: each memory
that has something to say adds a_i to the logit of its guess, before the
softmax of the network, with a_i = W [h, signals] + c (zero at the start,
so the cell starts as that of tops114.py); a "copy" path of the kind of the
pointer networks, but from the memories.  It also sharpens: two memories
saying the same byte add up in the logits, which the linear mixture of the
gate cannot do.

    rotate114t.py --guesses 2      the cell of tops114.py with the next bytes ("ahead")
    rotate114t.py --guesses 3      the cell of tops114.py with the path to the output ("lift")
    rotate114t.py --guesses 4      both
"""
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import cache114 as cache
import tops114 as tops
from cache114 import lm

AHEAD = (8, 16, 24, "w1")     # the memories of the document whose continuation is given
STEPS = 3                     # bytes 2..STEPS+1 after the context
EXTRA = len(AHEAD) * STEPS
NONE = tops.NONE


def previous(z, split):
    """For each position, the last earlier position of the same context in the same document (-1 if none)."""
    key = (z + split.doc.astype(np.uint64) * lm.MULT) >> np.uint64(8)
    order = np.argsort(key, kind="stable")
    ks = key[order]
    again = np.zeros(len(key), dtype=bool)
    again[1:] = ks[1:] == ks[:-1]
    prev = np.full(len(key), -1, dtype=np.int64)
    prev[order[1:][again[1:]]] = order[:-1][again[1:]]
    return prev


def continuation(prev, x):
    """Bytes 2..STEPS+1 after the earlier place (-1 where there is none or it is not read yet)."""
    n = len(x)
    out = np.full((n, STEPS), -1, dtype=np.int16)
    here = np.arange(n, dtype=np.int64)
    for d in range(1, STEPS + 1):
        q = prev + d
        ok = (prev >= 0) & (q < here)
        out[ok, d - 1] = x[q[ok]]
    return out


def ahead_of(split):
    return np.concatenate([continuation(previous(lm.context_of(split, k), split), split.x) for k in AHEAD], -1)


def features(view, pairs, folder):
    f = tops.features(view, pairs, folder)
    f.la = ahead_of(view.text)[view.skip:view.skip + view.size].copy()
    return f


def build(data, pairs, folder, test="standard", small=0.0):
    path = os.path.join(folder, "ahead.json")
    if os.path.exists(path):
        return
    _, valid, test_range = cache.layout(data, test, small)
    for name, (a, b) in (("valid", valid), ("test", test_range)):
        np.save(os.path.join(folder, "%s.la.npy" % name), ahead_of(cache.Text(data[a:b])))
    json.dump(dict(version=1, ahead=[str(k) for k in AHEAD], steps=STEPS), open(path, "w"))


def split_features(folder, name, pairs):
    f = tops.split_features(folder, name, pairs)
    f.la = np.load(os.path.join(folder, "%s.la.npy" % name))
    return f


class Lesson(tops.Lesson):
    def continued(self, idx):
        la = torch.from_numpy(self.f.la[idx].astype(np.int64))
        return la.clamp(min=0), la >= 0


class Reader(tops.Reader):
    """tops114.Reader that also reads the continuations of the memories of the document (ahead) and/or
    adds to the logit of each guess (lift)."""

    def __init__(self, hidden, closers=(), experts=0, signals=0, emb=64, gate=64, dropout=0.0, guess=4,
                 ahead=True, lift=False):
        super().__init__(hidden, closers, experts, signals, emb, gate, dropout, guess)
        self.ahead, self.lifts = ahead, lift
        if ahead:
            extra = 14 if self.kinds else 0
            n = experts + EXTRA
            self.guess = nn.Embedding(n * (NONE + 1), guess)
            self.register_buffer("offset", torch.arange(n, dtype=torch.long) * (NONE + 1))
            self.lstm = nn.LSTM(emb + extra + n * guess, hidden, batch_first=True)
        if lift:
            self.lift = nn.Linear(hidden + signals, experts)
            nn.init.zeros_(self.lift.weight)
            nn.init.zeros_(self.lift.bias)

    def forward(self, prev, state=None, stack=None, signals=None, have=None, guesses=None, ahead=None, known=None):
        e = self.emb(prev)
        parts = [e]
        if self.kinds:
            kind, depth, misfits = stack
            s = torch.cat([self.kind(kind), self.depth(depth.clamp(max=7)), self.misfit(misfits.clamp(max=2))], -1)
            parts.append(s)
        says = have[..., 1:]
        all_says, all_guesses = (torch.cat([says, known], -1), torch.cat([guesses, ahead], -1)) if self.ahead else (
            says, guesses)
        g_in = torch.where(all_says, all_guesses, torch.full_like(all_guesses, NONE))
        parts.append(self.guess(g_in + self.offset).flatten(-2))
        h, state = self.lstm(torch.cat(parts, -1), state)
        if self.dropout:
            h = F.dropout(h, self.dropout, self.training)
        logits = self.out(h)
        if self.lifts:
            a = self.lift(torch.cat([h, signals], -1))
            logits = logits.scatter_add(-1, guesses, torch.where(says, a, torch.zeros_like(a)))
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
    guesses = lesson.guesses(idx).to(device)
    ahead, known = (v.to(device) for v in lesson.continued(idx)) if model.ahead else (None, None)
    logp, logg, state = model(prev, state, stack, signals, have, guesses, ahead, known)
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
