"""Stage 115: the reader of second114.py with one head of attention over its own past.

The probe of this stage (probe115.py) found that longer contexts in the memories would give a right guess where
the cell has none at only 0.3 % of the valid bytes: what is left is the work of the reader.  An old step there,
taken by SHA-RNN (one head of attention on an LSTM), is tried here in its smallest form:

  * after the LSTM, each byte asks one question q = Wq h of the last `span` hidden states before its piece of
    128 steps and of those of its piece up to itself (keys Wk h, values Wv h, `width` numbers each);
  * the answer goes back through Wo (zero at the start, so the cell begins as that of second114.py) and is
    added to h: h' = h + Wo o.  Everything after the LSTM (the logits, the lift of the guesses, the gate) reads h';
  * the keys and values of the last `span` bytes are kept in the state, like the state of the LSTM, without
    gradient across pieces.  No positions are given: the LSTM state carries them.

The valid text is read in pieces of 128 steps, as in training, so a byte sees as far back as it was taught to.

    rotate115.py --attend 1
"""
import math
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage114"))
import second114  # noqa: E402
from second114 import NONE, lm, tops  # noqa: E402,F401

STEPS = 128


class Reader(second114.Reader):
    def __init__(self, hidden, closers=(), experts=0, signals=0, emb=64, gate=64, dropout=0.0, guess=4,
                 span=256, width=64):
        super().__init__(hidden, closers, experts, signals, emb, gate, dropout, guess)
        self.span, self.width = span, width
        self.q = nn.Linear(hidden, width)
        self.k = nn.Linear(hidden, width)
        self.v = nn.Linear(hidden, width)
        self.o = nn.Linear(width, hidden)
        nn.init.zeros_(self.o.weight)
        nn.init.zeros_(self.o.bias)

    def attend(self, h, memory):
        b, t, _ = h.shape
        q, k, v = self.q(h), self.k(h), self.v(h)
        if memory is None:
            mk, mv = h.new_zeros(b, 0, self.width), h.new_zeros(b, 0, self.width)
            ok = torch.zeros(b, 0, dtype=torch.bool, device=h.device)
        else:
            mk, mv, ok = memory
        keys, values = torch.cat([mk, k], 1), torch.cat([mv, v], 1)
        mine = torch.ones(t, t, dtype=torch.bool, device=h.device).tril()
        allowed = torch.cat([ok[:, None, :].expand(b, t, ok.shape[1]), mine[None].expand(b, t, t)], -1)
        score = (q @ keys.transpose(1, 2)) / math.sqrt(self.width)
        a = F.softmax(score.masked_fill(~allowed, float("-inf")), -1)
        h = h + self.o(a @ values)
        ok = torch.cat([ok, torch.ones(b, t, dtype=torch.bool, device=h.device)], 1)
        return h, (keys[:, -self.span:], values[:, -self.span:], ok[:, -self.span:])

    def forward(self, prev, state=None, stack=None, signals=None, have=None, guesses=None, second=None):
        lstm_state, memory = (None, None) if state is None else (state[:2], state[2:])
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
        h, memory = self.attend(h, memory)
        a = self.lift(torch.cat([h, signals], -1))
        n = guesses.shape[-1]
        logits = self.out(h).scatter_add(-1, guesses, torch.where(says, a[..., :n], torch.zeros_like(a[..., :n])))
        logits = logits.scatter_add(-1, second, torch.where(says2, a[..., n:], torch.zeros_like(a[..., n:])))
        logp = F.log_softmax(logits, -1)
        agree = torch.where(says, logp.gather(-1, guesses).clamp(min=-16.0) / 8.0, torch.zeros_like(guesses, dtype=logp.dtype))
        g = [h, signals] + ([s] if self.kinds else []) + [agree]
        g = self.gate(torch.cat(g, -1))
        g = g.masked_fill(~have, float("-inf"))
        return logp, F.log_softmax(g, -1), tuple(lstm_state) + tuple(memory)


Lesson = second114.Lesson
features, split_features, build, read = (second114.features, second114.split_features, second114.build,
                                         second114.read)


def evaluate_stream(model, lesson, dm=True, streams=16, steps=STEPS, warm=2048, closers=None):
    return second114.evaluate_stream(model, lesson, dm, streams, steps, warm, closers)
