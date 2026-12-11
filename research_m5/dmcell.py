"""The Dream Machine cell: a sequence model whose only memory is exact parts (stages 109 and 110).

Stages 104-108 asked a network to do the logic of a rule: to guess what it is made of, to imagine the values of its
hidden numbers. Five times it saw the hidden state only where a solver needed no help. The Dream Machine (Kireiko 2026,
the detector built on the parts of stage 81) turns the roles round: there the network is not allowed to decide or to
remember. It only marks ticks with a symbol; exact parts (a counter, a level, a circle) count the marks, and the answer
is read off the parts. The network is taught through a soft count and then hardened, so that what it says is a mark or
not a mark; the rules over the marks are found by an exact search, priced in bits.

Here the same order of authority is made into a cell for sequences, taught from the answers alone:

  - The state of the cell is a bank of exact parts and nothing else. Counters: whole numbers from 0, read only as 0, 1,
    2, '3 or more', and of every two counters, which holds more. Levels of 2 to 7 values that stop at both ends.
    Circles of 2 to 12 values. States of 4 and 8 values that go from any value to any. Tapes: symbols in the order they
    were written (write the symbol at the end, take the last one away, take the first one away), read as: nothing on
    it, its last symbol, the one before the last, its first symbol. The parts have no weights.
  - The network (the reader) has no memory. At every symbol it sees the symbol and the readings of the parts and
    chooses, for every part, one action.
  - The answer after every symbol is read from the readings of the parts.
  - While it is taught, an action is a share of every action and a counter may hold 2.3; then the shares are driven to
    0 and 1 (the hardening of the Dream Machine), and at the end the forward pass is exact: every action is one action,
    every part holds a whole value. What is left is a machine with a finite table: (symbol, readings) -> actions, and
    readings -> answer. It can be printed and checked, and on a story of any length it does what its table says.
  - The price in bits, three times over. In the gradient: every part pays the root of how often it is moved. In the
    choice of the bank: the cell is taught with the cheapest set of parts first (finite parts only; counters and
    levels of 2; tapes and levels of 2; both; everything), and of the machines that explain everything taught, the one
    with the shortest table is kept. After the gradient: a part without which the readings explain no less is stopped.
  - The exact search has the last word. A machine left at 99.5 % by the gradient is mended row by row: the action of
    one part in one row is changed when the readings then explain more of what was taught.
  - 'Sure': an answer is sure when the machine explains everything it was taught and every row of the table used on
    the way to the answer was used on the stories taught on. A row never seen is the network guessing, and is said to
    be so; a machine that does not explain what it was taught is sure of nothing.

Stage 110. On the test of stage 109 the gradient was the weak place: the machine was in the bank and was not found, or
was found smeared over thousands of rows. So the machine is first searched for without a gradient (exact.py: the
control by merging states, the parts by plans gone through one by one, counters by linear algebra); only when that
search finds no machine is the cell taught as above. --no-search is the cell of stage 109.

The rivals are an LSTM, an LSTM with a stack and a causal transformer taught on the same stories with the same answers
after every symbol.

    python dmcell.py FOLDER [NAMES ...] [--kinds dm lstm stack transformer] [--stories 2000] [--longest 24] [--seeds 2]
"""
import argparse, itertools, os, random, sys, time
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from worlds import strict
import exact

COUNTERS = 6
LEVELS = (2, 2, 2, 2, 3, 4, 5, 6, 7)
CIRCLES = (2, 3, 4, 5, 6, 7, 12)
STATES = (4, 8)  # a state holds one of up to 8 values and goes from any of them to any (keep, to value 0, to value 1, ...)
STEPS = (1, -1, 2, -2, 3, -3)
READ = 3  # a counter is read as 0, 1, 2, or 3 and more
TAPES = 2  # a tape holds symbols in the order they were written: write the symbol at the end, take the last one away, take
# the first one away; it is read as: nothing on it, its last symbol, the one before the last, its first symbol
KEEP = 1.0  # the bias of 'keep' at the start: a part moves when there is a reason to
FP, FH = 0.3, 0.45  # (of the epochs: when the price begins, when the hardening begins)
MEND, SMALL, PATIENCE = 97.0, 48, 300  # (a table is mended when it explains at least 97 %, for at most 300 seconds; a
# table of at most 48 rows that explains everything is small: no dearer bank is tried after it)
AGAIN, MORE = 8, 20  # (how many more times a story got wrong is taught; epochs added for a machine nearly there)
LAM = 1.0  # the weight of the hardening at its full (of every part: a part half-way between two actions costs half of it)
PRICE = 0.1  # the price of moving: of every part, the root of how often it is moved (a part never moved costs nothing,
# and a machine of one counter is cheaper than the same answers spread over ten parts: the price in bits of the search)


class Cell(nn.Module):
    def __init__(self, nsym, nlab, hidden=64, emb=16, bank="all"):
        super().__init__()
        sizes = LEVELS + CIRCLES + STATES
        self.nf, self.nmax = len(sizes), max(sizes)
        self.AC, self.AF = len(STEPS) + 2, len(STEPS) + 3  # keep, the steps, to 0 (and, of a level or circle, to the top)
        M = torch.zeros(self.nf, self.AF, self.nmax, self.nmax)  # M[p, a, i, j] = 1: action a takes value i of part p to j
        mask = torch.zeros(self.nf, self.nmax, dtype=torch.bool)
        for p, n in enumerate(sizes):
            mask[p, :n] = True
            for i in range(n):
                M[p, 0, i, i] = 1
                if p >= len(LEVELS) + len(CIRCLES):
                    for a in range(1, self.AF):
                        M[p, a, i, a - 1 if a - 1 < n else i] = 1
                    continue
                for a, d in enumerate(STEPS):
                    M[p, 1 + a, i, (i + d) % n if p >= len(LEVELS) else min(max(i + d, 0), n - 1)] = 1
                M[p, self.AF - 2, i, 0] = 1
                M[p, self.AF - 1, i, n - 1] = 1
        self.register_buffer("M", M)
        self.register_buffer("mask", mask)
        self.register_buffer("delta", torch.tensor((0,) + STEPS + (0,), dtype=torch.float))
        self.register_buffer("ks", torch.arange(1, READ + 1).float())
        pairs = list(itertools.combinations(range(COUNTERS), 2))
        self.register_buffer("pi", torch.tensor([i for i, _ in pairs]))
        self.register_buffer("pj", torch.tensor([j for _, j in pairs]))
        self.V, self.AT = nsym, 4  # (of a tape: keep, write, take the last, take the first)
        self.R = COUNTERS * READ + 2 * len(pairs) + sum(sizes) + TAPES * (1 + 3 * nsym)  # (and of every two counters: which holds more)
        self.emb = nn.Embedding(nsym, emb)
        self.reader = nn.Sequential(nn.Linear(emb + self.R, hidden), nn.ReLU(),
                                    nn.Linear(hidden, COUNTERS * self.AC + self.nf * self.AF + TAPES * self.AT))
        self.head = nn.Sequential(nn.Linear(self.R, 32), nn.ReLU(), nn.Linear(32, nlab))
        with torch.no_grad():
            b = self.reader[-1].bias
            b.zero_()
            b[:COUNTERS * self.AC].view(COUNTERS, self.AC)[:, 0] = KEEP
            b[COUNTERS * self.AC:COUNTERS * self.AC + self.nf * self.AF].view(self.nf, self.AF)[:, 0] = KEEP
            if TAPES:
                b[COUNTERS * self.AC + self.nf * self.AF:].view(TAPES, self.AT)[:, 0] = KEEP
        self.parts = [(p * self.AC, self.AC) for p in range(COUNTERS)] + \
                     [(COUNTERS * self.AC + p * self.AF, self.AF) for p in range(self.nf)] + \
                     [(COUNTERS * self.AC + self.nf * self.AF + p * self.AT, self.AT) for p in range(TAPES)]
        self.register_buffer("lock", torch.zeros(len(b)))  # (a part that is stopped can only keep)
        self.register_buffer("mix", torch.randint(1, 2 ** 40, (self.R,), generator=torch.Generator().manual_seed(1)))
        self.fixes = []  # (rows of the table set by the exact search after the gradient: (row, part, action))
        flag = lambda p: COUNTERS <= p < COUNTERS + len(LEVELS) and LEVELS[p - COUNTERS] == 2
        free = {"finite": lambda p: COUNTERS <= p < COUNTERS + self.nf,  # (levels, circles, states: a machine of finitely many states)
                "count": lambda p: p < COUNTERS or flag(p),  # (counters and levels of 2: a machine that counts)
                "tape": lambda p: p >= COUNTERS + self.nf or flag(p),  # (tapes and levels of 2: a machine that keeps an order)
                "both": lambda p: p < COUNTERS or p >= COUNTERS + self.nf or flag(p),
                "all": lambda p: True}[bank]
        for p in range(len(self.parts)):
            if not free(p):
                self.stop(p)

    def stop(self, p):
        i, n = self.parts[p]
        self.lock[i + 1:i + n] = -1e4

    def rows(self, x, r):
        """Of every row (the readings r before a symbol x): one whole number that names it."""
        return (r.long() * self.mix).sum(-1) * 64 + x

    def kind(self, p):
        return "counter" if p < COUNTERS else "tape" if p >= COUNTERS + self.nf else \
            (["level"] * len(LEVELS) + ["circle"] * len(CIRCLES) + ["state"] * len(STATES))[p - COUNTERS] + \
            f" of {(LEVELS + CIRCLES + STATES)[p - COUNTERS]}"

    def read_tapes(self, pw, pr, T, hard):
        z = torch.zeros_like(pw[..., :1])
        none = (pw * pr).sum(-1, keepdim=True)  # (the end is where the beginning is: nothing on the tape)
        one = (pw[..., 1:] * pr[..., :-1]).sum(-1, keepdim=True)
        last = (torch.cat([pw[..., 1:], z], -1).unsqueeze(-1) * T).sum(2) * (1 - none)
        before = (torch.cat([pw[..., 2:], z, z], -1).unsqueeze(-1) * T).sum(2) * (1 - none - one).clamp(min=0)
        first = (pr.unsqueeze(-1) * T).sum(2) * (1 - none)
        t = torch.cat([none, last, before, first], -1).flatten(1)
        return t.round() if hard else t

    def read(self, c, d, t, tau, hard):
        diff = c[:, self.pi] - c[:, self.pj]
        if hard:
            return torch.cat([(c.unsqueeze(-1) >= self.ks - 0.5).float().flatten(1), (diff > 0.5).float(),
                              (diff < -0.5).float(), d[:, self.mask], t], 1)
        return torch.cat([torch.sigmoid((c.unsqueeze(-1) - self.ks + 0.5) / tau).flatten(1), torch.sigmoid((diff - 0.5) / tau),
                          torch.sigmoid((-diff - 0.5) / tau), d[:, self.mask], t], 1)

    def forward(self, x, hard=False, tau=0.3, rows=False, temp=1.0):
        """x: (B, L) symbols. The answers after 0..L symbols, (B, L + 1, labels); how far the actions are from one
        action each; and, with rows, the readings before every symbol and after the last (for the table)."""
        B, L = x.shape
        c = torch.zeros(B, COUNTERS, device=x.device)
        d = torch.zeros(B, self.nf, self.nmax, device=x.device)
        d[:, :, 0] = 1
        pw = torch.zeros(B, TAPES, L + 2, device=x.device)  # (where the end of a tape is, where its beginning is, what is written)
        pw[:, :, 0] = 1
        pr, T = pw.clone(), torch.zeros(B, TAPES, L + 2, self.V, device=x.device)
        nc, nf = COUNTERS * self.AC, self.nf * self.AF
        taped = bool((self.lock[nc + nf:] == 0).view(TAPES, self.AT)[:, 1].any()) if TAPES else False  # (is any tape free to move)
        rt = self.read_tapes(pw, pr, T, hard)
        r = self.read(c, d, rt, tau, hard)
        outs, soft, seen, moved = [self.head(r)], [], [r], []
        for t in range(L):
            z = self.reader(torch.cat([self.emb(x[:, t]), r], 1)) + self.lock
            pc = torch.softmax(z[:, :nc].view(B, COUNTERS, self.AC) / temp, -1)
            pf = torch.softmax(z[:, nc:nc + nf].view(B, self.nf, self.AF) / temp, -1)
            pt = torch.softmax(z[:, nc + nf:].view(B, TAPES, self.AT) / temp, -1)
            soft.append((1 - (pc ** 2).sum(-1)).sum(-1) + (1 - (pf ** 2).sum(-1)).sum(-1) + (1 - (pt ** 2).sum(-1)).sum(-1))  # (summed over the parts)
            if hard:
                ic, jf, it = pc.argmax(-1), pf.argmax(-1), pt.argmax(-1)
                if self.fixes:
                    k = self.rows(x[:, t], r)
                    for row, p, act in self.fixes:
                        m = k == row
                        if p < COUNTERS:
                            ic[m, p] = act
                        elif p < COUNTERS + self.nf:
                            jf[m, p - COUNTERS] = act
                        else:
                            it[m, p - COUNTERS - self.nf] = act
                pc = torch.nn.functional.one_hot(ic, self.AC).float()
                pf = torch.nn.functional.one_hot(jf, self.AF).float()
                pt = torch.nn.functional.one_hot(it, self.AT).float()
            moved.append(torch.cat([1 - pc[..., 0], 1 - pf[..., 0], 1 - pt[..., 0]], 1))
            c = torch.relu(c + (pc * self.delta).sum(-1)) * (1 - pc[..., -1])
            d = torch.einsum("bpa,bpi,paij->bpj", pf, d, self.M)
            if taped:
                none = (pw * pr).sum(-1)  # (nothing is taken from a tape with nothing on it)
                write, take, serve = pt[..., 1:2], (pt[..., 2] * (1 - none)).unsqueeze(-1), (pt[..., 3] * (1 - none)).unsqueeze(-1)
                at = (write * pw).unsqueeze(-1)
                T = T * (1 - at) + at * torch.nn.functional.one_hot(x[:, t], self.V).float()[:, None, None, :]
                z0 = torch.zeros_like(pw[..., :1])
                pw = pw * (1 - write - take) + write * torch.cat([z0, pw[..., :-1]], -1) + take * torch.cat([pw[..., :1] + pw[..., 1:2], pw[..., 2:], z0], -1)
                pr = pr * (1 - serve) + serve * torch.cat([z0, pr[..., :-1]], -1)
                if hard:
                    pw, pr, T = pw.round(), pr.round(), T.round()
                rt = self.read_tapes(pw, pr, T, hard)
            r = self.read(c, d, rt, tau, hard)
            outs.append(self.head(r))
            if rows:
                seen.append(r)
        gini = torch.stack(soft, 1) if soft else torch.zeros(B, 0, device=x.device)
        self.moved = torch.stack(moved, 1) if moved else None  # (B, L, parts)
        return torch.stack(outs, 1), gini, (torch.stack(seen, 1) if rows else None)


STACK = 8  # (of the rival with a stack: the size of what it puts on it)
SURE = 0.99  # (a rival has no word 'sure': it is taken to be sure of an answer it gives with at least this probability)


class Rival(nn.Module):
    """An LSTM, a causal transformer with sinusoidal places, or an LSTM with a stack it can put a vector on, take the
    top one from, or leave (Joulin, Mikolov 2015; the Stack-RNN of Deletang et al. 2022, with an LSTM as its core),
    saying the answer after every symbol."""

    def __init__(self, kind, nsym, nlab, width, layers):
        super().__init__()
        self.kind, self.width = kind, width
        self.emb = nn.Embedding(nsym + 1, width)  # (the last one stands before the first symbol)
        if kind == "lstm":
            self.body = nn.LSTM(width, width, num_layers=layers, batch_first=True)
        elif kind == "stack":
            self.body = nn.LSTMCell(width + STACK, width)
            self.act, self.val = nn.Linear(width, 3), nn.Linear(width, STACK)
        else:
            layer = nn.TransformerEncoderLayer(width, 4, 4 * width, dropout=0.0, batch_first=True, norm_first=True)
            self.body = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = nn.Linear(width, nlab)

    def forward(self, x):
        B, L = x.shape
        x = torch.cat([torch.full((B, 1), self.emb.num_embeddings - 1, device=x.device), x], 1)
        h = self.emb(x)
        if self.kind == "lstm":
            h, _ = self.body(h)
        elif self.kind == "stack":
            st = torch.zeros(B, L + 2, STACK, device=x.device)
            hc = (torch.zeros(B, self.width, device=x.device), torch.zeros(B, self.width, device=x.device))
            zero, hs = st[:, :1], []
            for t in range(L + 1):
                hc = self.body(torch.cat([h[:, t], st[:, 0]], 1), hc)
                a = torch.softmax(self.act(hc[0]), -1)[:, :, None, None]  # (put on top, take the top away, leave)
                st = a[:, 0] * torch.cat([torch.tanh(self.val(hc[0]))[:, None], st[:, :-1]], 1) + \
                    a[:, 1] * torch.cat([st[:, 1:], zero], 1) + a[:, 2] * st
                hs.append(hc[0])
            h = torch.stack(hs, 1)
        else:
            p = torch.arange(L + 1, device=x.device).float()[:, None]
            i = torch.arange(0, self.width, 2, device=x.device).float()
            pe = torch.zeros(L + 1, self.width, device=x.device)
            pe[:, 0::2], pe[:, 1::2] = torch.sin(p / 10000 ** (i / self.width)), torch.cos(p / 10000 ** (i / self.width))
            causal = torch.triu(torch.ones(L + 1, L + 1, device=x.device, dtype=torch.bool), 1)
            h = self.body(h + pe, mask=causal)
        return self.out(h)


def alive(rule, syms, n, rng, tries=3, deep=6):
    """As worlds/strict.py: a story whose every symbol is chosen among those after which the answer is not final."""
    w = []
    for _ in range(n):
        ok = [s for s in syms if not strict.sink(rule, syms, w + [s], rng, tries, deep)]
        w.append(rng.choice(ok or syms))
    return w


def stories(rule, syms, n, longest, rng):
    """Half of the stories random, half kept alive, of 1..longest symbols, each with the answer after every symbol."""
    out = []
    for i in range(n):
        L = rng.randint(1, longest)
        w = alive(rule, syms, L, rng) if i % 2 else [rng.choice(syms) for _ in range(L)]
        out.append((w, [rule(w[:j]) for j in range(L + 1)]))
    return out


def tensors(data, sid, lid):
    L = max(len(w) for w, _ in data)
    X = torch.zeros(len(data), L, dtype=torch.long)
    Y = torch.full((len(data), L + 1), -1, dtype=torch.long)
    for i, (w, ys) in enumerate(data):
        X[i, :len(w)] = torch.tensor([sid[s] for s in w])
        Y[i, :len(ys)] = torch.tensor([lid.get(y, -2) for y in ys])  # (an answer never taught is never right)
    return X, Y


def ends(ws, sid, lid):
    """Test stories, of which only the last answer is asked: (symbols, answers with the last one true)."""
    L = max(len(w) for w, _ in ws)
    X = torch.zeros(len(ws), L, dtype=torch.long)
    Y = torch.full((len(ws), L + 1), -1, dtype=torch.long)
    for i, (w, y) in enumerate(ws):
        X[i, :len(w)] = torch.tensor([sid[s] for s in w])
        Y[i, :len(w)] = 0
        Y[i, len(w)] = lid.get(y, -2)
    return X, Y


def pack(r):
    """Readings (.., R) of zeros and ones as bytes, one key a row."""
    a = np.packbits(r.cpu().numpy().astype(np.uint8), axis=-1)
    return a.reshape(-1, a.shape[-1])


def table(model, X, Y):
    """The rows of the hardened machine used on the stories taught on: (symbol, readings) and readings shown."""
    moves, shows = set(), {}
    model.eval()
    with torch.no_grad():
        for b in range(0, len(X), 500):
            x, y = X[b:b + 500], Y[b:b + 500]
            _, _, r = model(x, hard=True, rows=True)
            k = pack(r).reshape(len(x), r.shape[1], -1)
            ok = (y >= 0).numpy()
            for i in range(len(x)):
                n = int(ok[i].sum()) - 1
                for t in range(n):
                    moves.add((int(x[i, t]), k[i, t].tobytes()))
                for t in range(n + 1):
                    shows.setdefault(k[i, t].tobytes(), {}).setdefault(int(y[i, t]), 0)
                    shows[k[i, t].tobytes()][int(y[i, t])] += 1
    return moves, {k: max(v, key=v.get) for k, v in shows.items()}  # (a reading shows the answer most often taught under it)


def answers(model, X, Y, tab=None, part=200, whole=True):
    """Of the hardened machine: the share of the last answers right, of all answers right, and (with its table) the
    share of last answers that are sure, and of those sure, the share right. A machine that does not explain the WHOLE
    of what it was taught is sure of nothing. Of a rival, in the third place: how many last answers it gives with a
    probability of at least 0.99, and how many of those are wrong."""
    last = every = total = sure = sure_right = 0
    model.eval()
    with torch.no_grad():
        for b in range(0, len(X), part):
            x, y = X[b:b + part], Y[b:b + part]
            if isinstance(model, Cell):
                out, _, r = model(x, hard=True, rows=tab is not None)
            else:
                out, r = model(x.to(next(model.parameters()).device)).cpu(), None
            g = out.argmax(-1)
            if tab is not None:  # (the display is the table where the reading was seen, the network where it was not)
                k = pack(r).reshape(len(x), r.shape[1], -1)
                for i in range(len(x)):
                    for t in range(r.shape[1]):
                        v = tab[1].get(k[i, t].tobytes())
                        if v is not None:
                            g[i, t] = v
            ok = y != -1
            n = ok.sum(1) - 1
            idx = torch.arange(len(x))
            hit = g[idx, n] == y[idx, n]
            last += hit.sum().item()
            every += ((g == y) & ok).sum().item()
            total += ok.sum().item()
            if tab is not None:
                for i in range(len(x)):
                    m = int(n[i])
                    s = whole and all((int(x[i, t]), k[i, t].tobytes()) in tab[0] for t in range(m)) and k[i, m].tobytes() in tab[1]
                    sure += s
                    sure_right += s and bool(hit[i])
            elif not isinstance(model, Cell):  # (a rival is 'sure' of an answer it gives with a probability of at least 0.99)
                s = torch.softmax(out.double(), -1)[idx, n].max(-1).values >= SURE
                sure += int(s.sum())
                sure_right += int((s & hit).sum())
    if tab is None:
        return 100 * last / len(X), 100 * every / total, None if isinstance(model, Cell) else (sure, sure - sure_right)
    return 100 * last / len(X), 100 * every / total, (100 * sure / len(X), 100 * sure_right / max(1, sure))


def missed(model, X, Y, part=1000):
    """Of the exact run: the stories with a wrong answer, and the share of all the answers that are right."""
    bad, right, total = [], 0, 0
    model.eval()
    with torch.no_grad():
        for b in range(0, len(X), part):
            y = Y[b:b + part]
            g = model(X[b:b + part], hard=True)[0].argmax(-1)
            ok = y != -1
            bad.append(((g != y) & ok).any(1))
            right += ((g == y) & ok).sum().item()
            total += ok.sum().item()
    return torch.cat(bad), 100 * right / total


def teach_cell(model, X, Y, epochs, rng, batch=128, lr=3e-3, log=None):
    """Free at first (shares of actions, counters that hold 2.3); from three tenths of the epochs the price of moving
    comes in; from 0.45 the hardening (the shares driven to 0 and 1, the readings and the choice sharpened); the last
    quarter with smaller steps, and the stories the exact run gets wrong gone through again. The machine kept is that
    of the epoch, from the hardening on, whose exact run answers most of what was taught; teaching stops when three
    epochs in a row it answers everything, and goes on for 20 epochs more when it is within 1 % of that.
    (Teaching the exact run itself with the gradient of the soft one, straight through, was tried first: it broke a
    machine of Dyck-1 that answered 99.99 % down to 73 %. A price from the first tenth of the epochs was tried too:
    0*1*0*1* was then never found, because a part was priced out before it was of use.)"""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = len(X)
    best, again, full = (-1.0, None), [], 0
    for ep in range(epochs + MORE):
        if ep == epochs and best[0] < 99.0:
            break  # (more epochs only for a machine that is nearly there)
        f = min(ep / epochs, 1.0)
        hard = False
        lam = 0.0 if f < FH else LAM * min(1.0, (f - FH) / 0.2)
        g = min(1.0, max(0.0, (f - FH) / 0.4))  # (0 until the hardening begins, 1 from four fifths on)
        tau, temp = 0.5 * 0.2 ** g, 0.1 ** g  # (the readings and the choice of an action sharpen: 0.5 -> 0.1, 1 -> 0.1)
        price = PRICE * min(1.0, max(0.0, (f - FP) / 0.15))  # (nothing at first, so that the parts begin to move at all)
        for g in opt.param_groups:
            g["lr"] = lr * (1.0 if f < FH + 0.3 else 0.3)
        model.train()
        order = list(range(n)) + again  # (the stories the exact run got wrong are gone through AGAIN more times)
        perm = torch.tensor(rng.sample(order, len(order)))
        tot = 0.0
        for b in range(0, len(perm), batch):
            i = perm[b:b + batch]
            x, y = X[i], Y[i]
            L = int((y >= 0).sum(1).max()) - 1
            x, y = x[:, :L], y[:, :L + 1]
            out, gini, _ = model(x, hard=hard, tau=tau, temp=temp)
            loss = nn.functional.cross_entropy(out.reshape(-1, out.shape[-1]), y.reshape(-1), ignore_index=-1)
            if L:
                valid = (y[:, 1:] >= 0).float()
                if lam:
                    loss = loss + lam * (gini * valid).sum() / valid.sum()
                use = (model.moved * valid.unsqueeze(-1)).sum((0, 1)) / valid.sum()  # (how often every part is moved)
                loss = loss + price * torch.sqrt(use + 1e-4).sum()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(i)
        if f >= FH:
            bad, ev = missed(model, X, Y)
            if ev >= best[0]:
                best = (ev, {k: v.clone() for k, v in model.state_dict().items()})
            if f >= FH + 0.2:
                again = (torch.nonzero(bad).flatten().tolist() * AGAIN)[:n]
            full = full + 1 if ev >= 100.0 else 0
            if log and (ep % 5 == 4 or ep == epochs - 1):
                log(f"      epoch {ep + 1}: loss {tot / len(perm):.4f}, the exact run answers {ev:.3f} % of what was taught (best {best[0]:.3f})")
            if full >= 3 and f >= FH + 0.2:
                break  # (hardened, and three epochs in a row everything taught is answered)
    if best[1] is not None:
        model.load_state_dict(best[1])


def explained(model, X, Y, part=1000):
    """Of the exact run on stories with their answers: the share of the answers that the readings explain (under every
    reading, the answer met most often), the answers not explained, the name of every row, how often every part moved."""
    H, use = [], 0
    model.eval()
    with torch.no_grad():
        for b in range(0, len(X), part):
            _, _, r = model(X[b:b + part], hard=True, rows=True)
            H.append((r.long() * model.mix).sum(-1))
            use = use + model.moved.sum((0, 1))
    H = torch.cat(H)
    ok = Y >= 0
    h, y = H[ok], Y[ok]
    _, inv = torch.unique(h, return_inverse=True)
    votes = torch.zeros(int(inv.max()) + 1, int(y.max()) + 1).index_put_((inv, y), torch.ones(len(y)), accumulate=True)
    right = votes.argmax(1)[inv] == y
    wrong = torch.zeros_like(ok)
    wrong[ok] = ~right
    return 100 * right.float().mean().item(), wrong, H[:, :-1] * 64 + X, use


def prune(model, X, Y):
    """An exact search after the gradient: a part is stopped for good when without it the readings of the exact run
    explain what was taught no worse. The parts least moved are tried first. What is left moving is returned."""
    base, _, _, use = explained(model, X, Y)
    for p in sorted((p for p in range(len(model.parts)) if use[p] > 0), key=lambda p: float(use[p])):
        saved = model.lock.clone()
        model.stop(p)
        ev = explained(model, X, Y)[0]
        if ev >= base:
            base = ev
        else:
            model.lock.copy_(saved)
    use = explained(model, X, Y)[3]
    return [p for p in range(len(model.parts)) if use[p] > 0]


def repair(model, X, Y, moving, rounds=24, top=8, log=None):
    """The exact search that mends the table. The gradient leaves machines that explain 99.5 % of what was taught and
    cannot be taught further: a row hardened to a wrong action does not move. So, as the rules of the Dream Machine are
    found by a search and not by a network: of the rows used just before the first answer not explained, the commonest
    are taken; in each, each moving part is given each of its actions in turn; the change after which the readings
    explain most is kept, if they explain more than before. Until everything is explained or nothing helps."""
    share, wrong, K, _ = explained(model, X, Y)
    rng, n, t0 = random.Random(0), len(X), time.process_time()  # (the time of this process: a busy machine does not cut the mending short)
    while share < 100.0 and rounds and time.process_time() - t0 < PATIENCE:
        rounds -= 1
        bad = torch.nonzero(wrong.any(1)).flatten().tolist()
        seen = {}
        for i in bad:
            t = int(torch.nonzero(wrong[i])[0])
            for back in (1, 2):
                if t - back >= 0:
                    seen[int(K[i, t - back])] = seen.get(int(K[i, t - back]), 0) + 3 - back
        sub = torch.tensor(sorted(set(bad[:300]) | set(rng.sample(range(n), min(n, 400)))))
        Xs, Ys = X[sub], Y[sub]
        base, trials = explained(model, Xs, Ys)[0], []
        for row in sorted(seen, key=seen.get, reverse=True)[:top]:
            for p in moving:
                for act in range(model.parts[p][1]):
                    model.fixes.append((row, p, act))
                    ev = explained(model, Xs, Ys)[0]
                    model.fixes.pop()
                    if ev > base:
                        trials.append((ev, row, p, act))
        best = None
        for _, row, p, act in sorted(trials, reverse=True)[:4]:  # (the best on the part of the stories are checked on all)
            model.fixes.append((row, p, act))
            full = explained(model, X, Y)
            model.fixes.pop()
            if full[0] > share and (best is None or full[0] > best[0][0]):
                best = (full, (row, p, act))
        if best is None:
            break
        model.fixes.append(best[1])
        share, wrong, K, _ = best[0]
        if log:
            log(f"      a row mended ({model.kind(best[1][1])}): {share:.3f} % explained")
    return share


def teach_rival(model, X, Y, epochs, rng, batch=128, lr=1e-3):
    opt, dev = torch.optim.Adam(model.parameters(), lr=lr), next(model.parameters()).device
    n = len(X)
    for ep in range(epochs):
        model.train()
        perm = torch.tensor(rng.sample(range(n), n))
        for b in range(0, n, batch):
            i = perm[b:b + batch]
            x, y = X[i], Y[i]
            L = int((y >= 0).sum(1).max()) - 1
            x, y = x.to(dev), y.to(dev)
            out = model(x[:, :L])
            loss = nn.functional.cross_entropy(out.reshape(-1, out.shape[-1]), y[:, :L + 1].reshape(-1), ignore_index=-1)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("names", nargs="*")
    ap.add_argument("--kinds", nargs="*", default=["dm", "lstm", "stack", "transformer"])
    ap.add_argument("--no-search", action="store_true", help="the cell as in stage 109: taught by the gradient alone")
    ap.add_argument("--search-only", action="store_true", help="no gradient when the search finds no machine")
    ap.add_argument("--stories", type=int, default=2000)
    ap.add_argument("--longest", type=int, default=24)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seeds", type=int, default=2, help="of the cell: seeds a bank")
    ap.add_argument("--banks", nargs="*", default=["finite", "count", "tape", "both", "all"], help="the parts the cell may move, the cheapest set first")
    ap.add_argument("--rival-seeds", type=int, default=1)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--widths", type=int, nargs="*", default=[48, 128], help="of the rivals: about the cell's weights, and their usual size")
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--device", default="cpu", help="of the rivals (the cell is small and runs on the processor)")
    ap.add_argument("--long", type=int, default=60, help="long stories kept alive, of 100 and of 500 symbols")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    log = lambda *x: print(*x, flush=True)
    names = sorted(d for d in os.listdir(a.folder) if os.path.exists(os.path.join(a.folder, d, "family.py")))
    for name in [n for n in names if not a.names or n in a.names]:
        syms, rule = strict.load(os.path.join(a.folder, name, "family.py"))
        t0 = time.time()
        data = stories(rule, syms, a.stories, a.longest, random.Random(7))
        labels = sorted({y for _, ys in data for y in ys})
        sid, lid = {s: i for i, s in enumerate(syms)}, {l: i for i, l in enumerate(labels)}
        X, Y = tensors(data, sid, lid)
        short = {2: 14, 3: 9, 4: 8, 5: 7, 6: 7, 7: 6, 8: 6}.get(len(syms), 5)  # (as worlds/strict.py)
        tests = {f"every<={short}": [(list(w), rule(w)) for n in range(1, short + 1) for w in itertools.product(syms, repeat=n)]}
        rs = random.Random(5)
        for L in (100, 500):
            tests[f"alive{L}"] = [(w, rule(w)) for w in (strict.alive(rule, syms, L, rs) for _ in range(a.long))]
        T = {k: ends(ws, sid, lid) for k, ws in tests.items()}
        log(f"{name}: {len(syms)} symbols, answers {labels}, {len(data)} stories of up to {a.longest} symbols ({time.time() - t0:.0f} s)")

        def score(model, tab=None, whole=True):
            return [(k,) + answers(model, Xt, Yt, tab, 2000 if k.startswith("every") else 60, whole)[::2] for k, (Xt, Yt) in T.items()]

        for kind in a.kinds:
            if kind == "dm" and not a.no_search:
                t1 = time.time()
                found = exact.search(data, syms, log=log)
                if found is not None:
                    bits, how, plan, m = found
                    cells = []
                    for k, ws in tests.items():
                        got = [exact.run(m, how, plan, w) + (y,) for w, y in ws]
                        right, sure = sum(g == y for g, _, y in got), sum(s for _, s, _ in got)
                        cells.append(f"{k} {100 * right / len(ws):.2f} sure {100 * sure / len(ws):.1f} sure-right {100 * sum(s and g == y for g, s, y in got) / max(1, sure):.2f}")
                    log(f"    dm search: {exact.words(how, plan, syms)}; a control of {len(m[1])} states and {len(m[0])} transitions, {bits:.0f} bits ({time.time() - t1:.0f} s)")
                    log(f"RESULT {name} dm weights 0 bank search-{how} seed 0 taught 100.000 rows {len(m[0])} parts {len(m[1])} mended 0 | " + " | ".join(cells))
                    continue
                log(f"    dm search: no machine ({time.time() - t1:.0f} s)" + ("" if a.search_only else "; the cell is taught by the gradient"))
                if a.search_only:
                    log(f"RESULT {name} dm weights 0 bank none seed 0 taught 0.000 rows 0 parts 0 mended 0 | " + " | ".join(f"{k} 0.00 sure 0.0 sure-right 0.00" for k in tests))
                    continue
            if kind == "dm":
                best, until = None, None
                for b, bank in enumerate(a.banks):
                    if best and best[0][0] and (len(best[4][0]) <= SMALL or b > until):
                        break  # (everything taught is explained: by a small table, or one more bank was tried for a shorter one)
                    for seed in range(a.seeds):
                        torch.manual_seed(seed)
                        model = Cell(len(syms), len(labels), a.hidden, bank=bank)
                        t1 = time.time()
                        teach_cell(model, X, Y, a.epochs, random.Random(seed), log=log if a.verbose else None)
                        moving = prune(model, X, Y)
                        before = explained(model, X, Y)[0]
                        if MEND <= before < 100.0:
                            repair(model, X, Y, moving, log=log if a.verbose else None)
                        tab = table(model, X, Y)
                        _, ev, _ = answers(model, X, Y, tab)
                        left = [model.kind(p) for p in moving]
                        log(f"    dm {bank} seed {seed}: every answer taught {ev:.3f} % (before the table was mended: {before:.3f} %, rows mended: {len(model.fixes)}), "
                            f"table of {len(tab[0])} rows and {len(tab[1])} readings shown, moving: {', '.join(left) or 'nothing'} ({time.time() - t1:.0f} s)")
                        key = (ev >= 100.0, ev if ev < 100.0 else -len(tab[0]))  # (all explained first; of those, the shortest table)
                        if best is None or key > best[0]:
                            best = (key, bank, seed, model, tab, ev, left)
                    if best[0][0] and until is None:
                        until = b + 1
                _, bank, seed, model, tab, ev, left = best
                sc = score(model, tab, ev >= 100.0)
                params = sum(p.numel() for p in model.parameters())
                log(f"RESULT {name} dm weights {params} bank {bank} seed {seed} taught {ev:.3f} rows {len(tab[0])} parts {len(left)} mended {len(model.fixes)} | " +
                    " | ".join(f"{k} {v:.2f} sure {s[0]:.1f} sure-right {s[1]:.2f}" for k, v, s in sc))
            else:
                for width in a.widths:
                    for seed in range(a.rival_seeds):
                        torch.manual_seed(seed)
                        model = Rival(kind, len(syms), len(labels), width, a.layers).to(a.device)
                        teach_rival(model, X, Y, a.epochs, random.Random(seed))
                        _, ev, _ = answers(model, X, Y)
                        sc = score(model)
                        params = sum(p.numel() for p in model.parameters())
                        log(f"RESULT {name} {kind}-{width} weights {params} seed {seed} taught {ev:.3f} | " +
                            " | ".join(f"{k} {v:.2f} sure99 {s[0]} wrong {s[1]}" for k, v, s in sc))


if __name__ == "__main__":
    main()
