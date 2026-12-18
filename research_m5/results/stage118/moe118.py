"""Stage 118: weights that cost no reading.  The cell of stage 116 (second guesses, a second LSTM at every byte) with
a block of experts after the two LSTMs, as the layers of experts between the LSTMs of Shazeer et al. (2017) and the
"main model of 6 billion weights of which 1 billion work on a token" of the Dream Machine.

  * after h' = h + W s (the two LSTMs), h'' = h' + g * E_k(h'), where E_k(x) = W2_k relu(W1_k x + b1_k) + b2_k is one of
    `many` experts of `inner` units, k the one the router (a linear map of h') gives the highest probability g;
    W2 and b2 start at zero, so the cell begins as that of stage 116;
  * the router is kept balanced by the loss of the Switch Transformer (Fedus et al., 2021): many * sum f_k P_k, with
    f_k the share of bytes sent to expert k and P_k the mean probability the router gives it, weighted 0.01;
  * --many 1 is the control: one expert, always working, the same reading per byte; --many 8 holds eight times its
    weights for the same reading.  Everything after (the logits, the lift of the guesses, the gate) reads h''.
"""
import math
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage116"))
sys.path.insert(0, os.path.join(HERE, "..", "stage114"))
import slow116  # noqa: E402
from slow116 import NONE, lm, second114  # noqa: E402,F401

BALANCE = 0.01


class Experts(nn.Module):
    def __init__(self, width, inner, many):
        super().__init__()
        self.many = many
        self.router = nn.Linear(width, many) if many > 1 else None
        bound = 1 / math.sqrt(width)
        self.w1 = nn.Parameter(torch.empty(many, width, inner).uniform_(-bound, bound))
        self.b1 = nn.Parameter(torch.zeros(many, inner))
        self.w2 = nn.Parameter(torch.zeros(many, inner, width))
        self.b2 = nn.Parameter(torch.zeros(many, width))
        self.aux, self.load = None, None

    def forward(self, h):
        shape = h.shape
        x = h.reshape(-1, shape[-1])
        if self.many == 1:
            self.aux = x.new_zeros(())
            self.load = torch.ones(1)
            return (F.relu(x @ self.w1[0] + self.b1[0]) @ self.w2[0] + self.b2[0]).reshape(shape)
        p = F.softmax(self.router(x), -1)
        g, e = p.max(-1)
        y = torch.zeros_like(x)
        for k in range(self.many):
            idx = (e == k).nonzero(as_tuple=True)[0]
            if idx.numel() == 0:
                continue
            xk = x.index_select(0, idx)
            yk = F.relu(xk @ self.w1[k] + self.b1[k]) @ self.w2[k] + self.b2[k]
            y = y.index_add(0, idx, yk * g.index_select(0, idx)[:, None])
        f = torch.bincount(e, minlength=self.many).to(x.dtype) / e.numel()
        self.aux = self.many * (f.detach() * p.mean(0)).sum()
        self.load = f.detach().cpu()
        return y.reshape(shape)


class Reader(slow116.Reader):
    def __init__(self, hidden, closers=(), experts=0, signals=0, emb=64, gate=64, dropout=0.0, guess=4,
                 slow=2, size=256, inner=512, many=8):
        super().__init__(hidden, closers, experts, signals, emb, gate, dropout, guess, slow, size)
        self.inner, self.many = inner, many
        self.moe = Experts(hidden, inner, many)

    def aux_loss(self):
        return BALANCE * self.moe.aux if self.moe.aux is not None else 0.0

    def forward(self, prev, state=None, stack=None, signals=None, have=None, guesses=None, second=None):
        b = prev.shape[0]
        if state is None:
            lstm_state = None
            z = prev.new_zeros(1, b, self.size, dtype=self.o.weight.dtype)
            slow_state, last, before = (z, z.clone()), z[0].clone(), torch.full_like(prev[:, 0], lm.BOS)
        else:
            lstm_state, slow_state, last, before = state[:2], state[2:4], state[4], state[5]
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
        h, lstm_state = self.lstm(torch.cat(parts, -1), lstm_state)
        if self.dropout:
            h = F.dropout(h, self.dropout, self.training)
        slow, slow_state, last = self.read_slow(h, self.ticks(prev, before), slow_state, last)
        h = h + self.o(slow)
        h = h + self.moe(h)
        a = self.lift(torch.cat([h, signals], -1))
        n = guesses.shape[-1]
        logits = self.out(h).scatter_add(-1, guesses, torch.where(says, a[..., :n], torch.zeros_like(a[..., :n])))
        logits = logits.scatter_add(-1, second, torch.where(says2, a[..., n:], torch.zeros_like(a[..., n:])))
        logp = F.log_softmax(logits, -1)
        agree = torch.where(says, logp.gather(-1, guesses).clamp(min=-16.0) / 8.0, torch.zeros_like(guesses, dtype=logp.dtype))
        g = [h, signals] + ([s] if self.kinds else []) + [agree]
        g = self.gate(torch.cat(g, -1))
        g = g.masked_fill(~have, float("-inf"))
        return logp, F.log_softmax(g, -1), tuple(lstm_state) + tuple(slow_state) + (last, prev[:, -1])


Lesson = second114.Lesson
features, split_features, build, read = (second114.features, second114.split_features, second114.build,
                                         second114.read)
evaluate_stream = slow116.evaluate_stream
