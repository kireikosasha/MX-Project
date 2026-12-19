"""Stage 120: is the depth of the reader in its weights or in its reading?

Stage 116 found that a second LSTM at every byte (h' = h + W s) is the lever (-1.03 % on dm-256 against the cell
without it), while the same weights spent on width gave -0.15 %; stage 118 found that weights without reading (eight
experts against one) give 0.3 %.  So is the gain of the second layer in its new weights or in the second pass of
reading over each byte?  Old answers: the stacked LSTMs of Graves (2013); depth with shared weights in the Universal
Transformer (Dehghani et al., 2018) and ALBERT (Lan et al., 2019); the pondering steps of Graves (2016).

  * --depth 2 (stage 116): the byte LSTM, then one LSTM of `size` units at every byte, h1 = h + W1 s1;
  * --depth 3: a third LSTM of `size` with its own weights after it, h2 = h1 + W2 s2, s2 = LSTM2(h1)
    (W2 zero at the start, so the cell begins as that of stage 116);
  * --depth 3 --share: the third pass is the second LSTM and its W again (the same weights read each byte twice,
    each pass with its own state): the reading of --depth 3, the weights of --depth 2.

The states of the passes are kept stacked in the state of the cell (as those of an LSTM of several layers).
"""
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


class Reader(slow116.Reader):
    def __init__(self, hidden, closers=(), experts=0, signals=0, emb=64, gate=64, dropout=0.0, guess=4,
                 size=256, depth=2, share=False):
        super().__init__(hidden, closers, experts, signals, emb, gate, dropout, guess, 2, size)
        assert depth >= 2
        self.passes, self.share = depth - 1, share
        more = 0 if share else depth - 2
        self.words = nn.ModuleList(nn.LSTM(hidden, size, batch_first=True) for _ in range(more))
        self.os = nn.ModuleList(nn.Linear(size, hidden) for _ in range(more))
        for o in self.os:
            nn.init.zeros_(o.weight)
            nn.init.zeros_(o.bias)

    def layer(self, i):
        return (self.word, self.o) if i == 0 or self.share else (self.words[i - 1], self.os[i - 1])

    def deep(self, h, state):
        hs, cs = state
        if hs.shape[0] != self.passes:  # the first call: zero states for every pass
            hs = hs.new_zeros(self.passes, *hs.shape[1:])
            cs = cs.new_zeros(self.passes, *cs.shape[1:])
        x, hn, cn = h, [], []
        for i in range(self.passes):
            lstm, o = self.layer(i)
            out, (a, c) = lstm(x, (hs[i:i + 1].contiguous(), cs[i:i + 1].contiguous()))
            x = x + o(out)
            hn.append(a)
            cn.append(c)
        return x, (torch.cat(hn), torch.cat(cn))

    def forward(self, prev, state=None, stack=None, signals=None, have=None, guesses=None, second=None):
        b = prev.shape[0]
        if state is None:
            lstm_state = None
            z = prev.new_zeros(self.passes, b, self.size, dtype=self.o.weight.dtype)
            slow_state, last = (z, z.clone()), z[0].clone()
        else:
            lstm_state, slow_state, last = state[:2], state[2:4], state[4]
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
        h, slow_state = self.deep(h, slow_state)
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
