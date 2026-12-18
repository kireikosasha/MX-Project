"""Stage 116: the reader of second114.py with a slow reader of words on top of it.

Stage 115 found where the bits of the cell go: 58 % of them in the first two bytes of a word, 41 % in the first
alone, and the memories, counted by bytes or by words, have nothing more to give there (probe115.py,
probe115w.py).  What is left is the choice of the next word, and that is the work of the reader.  A person reads
by words; the cell reads by bytes, and its one LSTM has to keep the spelling of the current word and the sense of
the text in the same state.  The old answer (the chunker of Schmidhuber, 1992; hierarchical RNNs of El Hihi and
Bengio, 1995; SpaceByte, 2024, with transformer blocks only after spaces) is a second, slow level:

  * the byte LSTM reads as before; its state h_t (made from the bytes before t) goes on as before;
  * a word LSTM of `size` units takes one step at the end of each word: at t when the byte t-2 is in a word and the
    byte t-1 is not (a word is a run of letters, digits and bytes >= 0x80), its input is h_t, which has read the
    whole word and the first byte after it;
  * its last output s is added to h at every byte until its next step: h' = h + W s (W zero at the start, so the
    cell begins as that of second114.py).  Everything after the LSTM (the logits, the lift of the guesses, the
    gate) reads h';
  * the state of the word LSTM, its last output and the last byte read are kept in the state of the cell.

--slow 1 is that; --slow 2 is the same word LSTM taking a step at every byte (the control: the same weights, a
second layer at the rate of bytes, about 6.5 times the steps).

    rotate116.py --slow 1 --size 256
"""
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage114"))
import second114  # noqa: E402
from second114 import NONE, lm, tops  # noqa: E402,F401

STEPS = 128


def word_table():
    t = torch.zeros(lm.BOS + 1, dtype=torch.bool)
    for lo, hi in ((48, 58), (65, 91), (97, 123), (128, 256)):
        t[lo:hi] = True
    return t


class Reader(second114.Reader):
    def __init__(self, hidden, closers=(), experts=0, signals=0, emb=64, gate=64, dropout=0.0, guess=4,
                 slow=1, size=256):
        super().__init__(hidden, closers, experts, signals, emb, gate, dropout, guess)
        assert slow in (1, 2)
        self.slow, self.size = slow, size
        self.word = nn.LSTM(hidden, size, batch_first=True)
        self.o = nn.Linear(size, hidden)
        nn.init.zeros_(self.o.weight)
        nn.init.zeros_(self.o.bias)
        self.register_buffer("is_word", word_table(), persistent=False)

    def ticks(self, prev, before):
        """True at t when the byte t-2 is in a word and the byte t-1 is not (--slow 1), or everywhere (--slow 2)."""
        if self.slow == 2:
            return torch.ones_like(prev, dtype=torch.bool)
        p2 = torch.cat([before[:, None], prev[:, :-1]], 1)
        return self.is_word[p2] & ~self.is_word[prev]

    def read_slow(self, h, tick, state, last):
        b, t, _ = h.shape
        if self.slow == 2:
            out, state = self.word(h, state)
            return out, state, out[:, -1]
        counts = tick.sum(1)
        n = int(counts.max())
        if n == 0:
            return last[:, None, :].expand(b, t, self.size), state, last
        order = torch.argsort((~tick).to(torch.uint8), dim=1, stable=True)[:, :n]
        inp = h.gather(1, order[..., None].expand(b, n, h.shape[-1]))
        packed = pack_padded_sequence(inp, counts.clamp(min=1).cpu(), batch_first=True, enforce_sorted=False)
        out, (hn, cn) = self.word(packed, state)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=n)
        none = (counts == 0)[None, :, None]
        hn, cn = torch.where(none, state[0], hn), torch.where(none, state[1], cn)
        ext = torch.cat([last[:, None, :], out], 1)  # a row without a step reads only ext[:, 0], its last output
        where = torch.cumsum(tick.long(), 1)
        s = ext.gather(1, where[..., None].expand(b, t, self.size))
        last = ext.gather(1, counts[:, None, None].expand(b, 1, self.size))[:, 0]
        return s, (hn, cn), last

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


def evaluate_stream(model, lesson, dm=True, streams=16, steps=STEPS, warm=2048, closers=None):
    return second114.evaluate_stream(model, lesson, dm, streams, steps, warm, closers)
