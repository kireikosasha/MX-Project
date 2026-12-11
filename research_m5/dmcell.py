"""The Dream Machine cell: a sequence model whose only memory is exact parts (stage 109).

Stages 104-108 asked a network to do the logic of a rule: to guess what it is made of, to imagine the values of its
hidden numbers. Five times it saw the hidden state only where a solver needed no help. The Dream Machine (Kireiko 2026,
the detector built on the parts of stage 81) turns the roles round: there the network is not allowed to decide or to
remember. It only marks ticks with a symbol; exact parts (a counter, a level, a circle) count the marks, and the answer
is read off the parts. The network is taught through a soft count and then hardened, so that what it says is a mark or
not a mark.

Here the same order of authority is made into a cell for sequences, taught by a gradient from the answers alone:

  - The state of the cell is a bank of exact parts and nothing else: counters (whole numbers from 0, read only as 0, 1,
    2, '3 or more'), levels of 2 to 7 values that stop at both ends, circles of 2 to 12 values. The parts have no
    weights.
  - The network (the reader) has no memory. At every symbol it sees the symbol and the readings of the parts and
    chooses, for every part, one action: keep, +1, -1, +2, -2, +3, -3, to 0, to the top.
  - The answer after every symbol is read from the readings of the parts.
  - While it is taught, an action is a share of every action and a counter may hold 2.3; then the shares are driven to
    0 and 1 (the hardening of the Dream Machine), and at the end the forward pass is exact: every action is one action,
    every part holds a whole value. What is left is a machine with a finite table: (symbol, readings) -> actions, and
    readings -> answer. It can be printed and checked, and on a story of any length it does what its table says.
  - 'Sure': an answer is sure when every row of the table used on the way to it was used on the stories taught on. A
    row never seen is the network guessing, and is said to be so.

The rivals are an LSTM and a causal transformer taught on the same stories with the same answers after every symbol.

    python dmcell.py FOLDER [NAMES ...] [--kinds dm lstm transformer] [--stories 2000] [--longest 24] [--seeds 4]
"""
import argparse, itertools, os, random, sys, time
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from worlds import strict

COUNTERS = 6
LEVELS = (2, 2, 2, 2, 3, 4, 5, 6, 7)
CIRCLES = (2, 3, 4, 5, 6, 7, 12)
STEPS = (1, -1, 2, -2, 3, -3)
READ = 3  # a counter is read as 0, 1, 2, or 3 and more
KEEP = 3.0  # the bias of 'keep' at the start: a part moves when there is a reason to
LAM = 1.0  # the weight of the hardening at its full (of every part: a part half-way between two actions costs half of it)
PRICE = 0.1  # the price of moving: of every part, the root of how often it is moved (a part never moved costs nothing,
# and a machine of one counter is cheaper than the same answers spread over ten parts: the price in bits of the search)


class Cell(nn.Module):
    def __init__(self, nsym, nlab, hidden=64, emb=16):
        super().__init__()
        sizes = LEVELS + CIRCLES
        self.nf, self.nmax = len(sizes), max(sizes)
        self.AC, self.AF = len(STEPS) + 2, len(STEPS) + 3  # keep, the steps, to 0 (and, of a level or circle, to the top)
        M = torch.zeros(self.nf, self.AF, self.nmax, self.nmax)  # M[p, a, i, j] = 1: action a takes value i of part p to j
        mask = torch.zeros(self.nf, self.nmax, dtype=torch.bool)
        for p, n in enumerate(sizes):
            mask[p, :n] = True
            for i in range(n):
                M[p, 0, i, i] = 1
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
        self.R = COUNTERS * READ + 2 * len(pairs) + sum(sizes)  # (and of every two counters: which holds more)
        self.emb = nn.Embedding(nsym, emb)
        self.reader = nn.Sequential(nn.Linear(emb + self.R, hidden), nn.ReLU(),
                                    nn.Linear(hidden, COUNTERS * self.AC + self.nf * self.AF))
        self.head = nn.Sequential(nn.Linear(self.R, 32), nn.ReLU(), nn.Linear(32, nlab))
        with torch.no_grad():
            b = self.reader[-1].bias
            b.zero_()
            b[:COUNTERS * self.AC].view(COUNTERS, self.AC)[:, 0] = KEEP
            b[COUNTERS * self.AC:].view(self.nf, self.AF)[:, 0] = KEEP

    def read(self, c, d, tau, hard):
        diff = c[:, self.pi] - c[:, self.pj]
        if hard:
            return torch.cat([(c.unsqueeze(-1) >= self.ks - 0.5).float().flatten(1), (diff > 0.5).float(),
                              (diff < -0.5).float(), d[:, self.mask]], 1)
        return torch.cat([torch.sigmoid((c.unsqueeze(-1) - self.ks + 0.5) / tau).flatten(1), torch.sigmoid((diff - 0.5) / tau),
                          torch.sigmoid((-diff - 0.5) / tau), d[:, self.mask]], 1)

    def forward(self, x, hard=False, tau=0.3, rows=False, temp=1.0):
        """x: (B, L) symbols. The answers after 0..L symbols, (B, L + 1, labels); how far the actions are from one
        action each; and, with rows, the readings before every symbol and after the last (for the table)."""
        B, L = x.shape
        c = torch.zeros(B, COUNTERS, device=x.device)
        d = torch.zeros(B, self.nf, self.nmax, device=x.device)
        d[:, :, 0] = 1
        r = self.read(c, d, tau, hard)
        outs, soft, seen, moved = [self.head(r)], [], [r], []
        for t in range(L):
            z = self.reader(torch.cat([self.emb(x[:, t]), r], 1))
            pc = torch.softmax(z[:, :COUNTERS * self.AC].view(B, COUNTERS, self.AC) / temp, -1)
            pf = torch.softmax(z[:, COUNTERS * self.AC:].view(B, self.nf, self.AF) / temp, -1)
            soft.append((1 - (pc ** 2).sum(-1)).sum(-1) + (1 - (pf ** 2).sum(-1)).sum(-1))  # (summed over the parts)
            moved.append(torch.cat([1 - pc[..., 0], 1 - pf[..., 0]], 1))  # (before hardening: the shares themselves)
            if hard:
                hc = torch.nn.functional.one_hot(pc.argmax(-1), self.AC).float()
                hf = torch.nn.functional.one_hot(pf.argmax(-1), self.AF).float()
                pc, pf = (hc + pc - pc.detach(), hf + pf - pf.detach()) if self.training else (hc, hf)
            c = torch.relu(c + (pc * self.delta).sum(-1)) * (1 - pc[..., -1])
            d = torch.einsum("bpa,bpi,paij->bpj", pf, d, self.M)
            r = self.read(c, d, tau, hard)
            outs.append(self.head(r))
            if rows:
                seen.append(r)
        gini = torch.stack(soft, 1) if soft else torch.zeros(B, 0, device=x.device)
        self.moved = torch.stack(moved, 1) if moved else None  # (B, L, parts)
        return torch.stack(outs, 1), gini, (torch.stack(seen, 1) if rows else None)


class Rival(nn.Module):
    """An LSTM, or a causal transformer with sinusoidal places, saying the answer after every symbol."""

    def __init__(self, kind, nsym, nlab, width, layers):
        super().__init__()
        self.kind, self.width = kind, width
        self.emb = nn.Embedding(nsym + 1, width)  # (the last one stands before the first symbol)
        if kind == "lstm":
            self.body = nn.LSTM(width, width, num_layers=layers, batch_first=True)
        else:
            layer = nn.TransformerEncoderLayer(width, 4, 4 * width, dropout=0.0, batch_first=True, norm_first=True)
            self.body = nn.TransformerEncoder(layer, layers)
        self.out = nn.Linear(width, nlab)

    def forward(self, x):
        B, L = x.shape
        x = torch.cat([torch.full((B, 1), self.emb.num_embeddings - 1, device=x.device), x], 1)
        h = self.emb(x)
        if self.kind == "lstm":
            h, _ = self.body(h)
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


def answers(model, X, Y, tab=None, part=200):
    """Of the hardened machine: the share of the last answers right, of all answers right, and (with its table) the
    share of last answers that are sure, and of those sure, the share right."""
    last = every = total = sure = sure_right = 0
    model.eval()
    with torch.no_grad():
        for b in range(0, len(X), part):
            x, y = X[b:b + part], Y[b:b + part]
            if isinstance(model, Cell):
                out, _, r = model(x, hard=True, rows=tab is not None)
            else:
                out, r = model(x), None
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
                    s = all((int(x[i, t]), k[i, t].tobytes()) in tab[0] for t in range(m)) and k[i, m].tobytes() in tab[1]
                    sure += s
                    sure_right += s and bool(hit[i])
    return 100 * last / len(X), 100 * every / total, (100 * sure / len(X), 100 * sure_right / max(1, sure)) if tab is not None else None


def teach_cell(model, X, Y, epochs, rng, batch=128, lr=3e-3, log=None):
    """Soft for the first two fifths (shares of actions, counters that hold 2.3), then hardened (the shares driven to 0
    and 1), the last three tenths with smaller steps. The machine kept is that of the epoch, from the hardening on,
    whose exact run answers most of what was taught. (Teaching the exact run itself with the gradient of the soft
    one, straight through, was tried first: it broke a machine of Dyck-1 that answered 99.99 % down to 73 %.)"""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = len(X)
    best = (-1.0, None)
    for ep in range(epochs):
        f = ep / epochs
        hard = False
        lam = 0.0 if f < 0.4 else LAM * min(1.0, (f - 0.4) / 0.2)
        g = min(1.0, max(0.0, (f - 0.4) / 0.4))  # (0 until the hardening begins, 1 from four fifths on)
        tau, temp = 0.5 * 0.2 ** g, 0.1 ** g  # (the readings and the choice of an action sharpen: 0.5 -> 0.1, 1 -> 0.1)
        price = PRICE * min(1.0, max(0.0, (f - 0.1) / 0.2))  # (nothing at first, so that the parts begin to move at all)
        for g in opt.param_groups:
            g["lr"] = lr * (1.0 if f < 0.7 else 0.3)
        model.train()
        perm = torch.tensor(rng.sample(range(n), n))
        tot = 0.0
        for b in range(0, n, batch):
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
        if f >= 0.4:
            _, ev, _ = answers(model, X, Y, part=1000)
            if ev >= best[0]:
                best = (ev, {k: v.clone() for k, v in model.state_dict().items()})
            if log and (ep % 10 == 9 or ep == epochs - 1):
                log(f"      epoch {ep + 1}: loss {tot / n:.4f}, the exact run answers {ev:.3f} % of what was taught (best {best[0]:.3f})")
    if best[1] is not None:
        model.load_state_dict(best[1])


def teach_rival(model, X, Y, epochs, rng, batch=128, lr=1e-3):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = len(X)
    for ep in range(epochs):
        model.train()
        perm = torch.tensor(rng.sample(range(n), n))
        for b in range(0, n, batch):
            i = perm[b:b + batch]
            x, y = X[i], Y[i]
            L = int((y >= 0).sum(1).max()) - 1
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
    ap.add_argument("--kinds", nargs="*", default=["dm", "lstm", "transformer"])
    ap.add_argument("--stories", type=int, default=2000)
    ap.add_argument("--longest", type=int, default=24)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--widths", type=int, nargs="*", default=[48, 128], help="of the rivals: about the cell's weights, and their usual size")
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--threads", type=int, default=1)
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

        def score(model, tab=None):
            return [(k,) + answers(model, Xt, Yt, tab, part=2000 if k.startswith("every") else 60)[::2] for k, (Xt, Yt) in T.items()]

        for kind in a.kinds:
            if kind == "dm":
                best = None
                for seed in range(a.seeds):
                    torch.manual_seed(seed)
                    model = Cell(len(syms), len(labels), a.hidden)
                    t1 = time.time()
                    teach_cell(model, X, Y, a.epochs, random.Random(seed), log=log if seed == 0 else None)
                    tab = table(model, X, Y)
                    _, ev, _ = answers(model, X, Y, tab)
                    log(f"    dm seed {seed}: every answer taught {ev:.3f} %, table of {len(tab[0])} rows and {len(tab[1])} readings shown ({time.time() - t1:.0f} s)")
                    key = (ev >= 100.0, ev if ev < 100.0 else -len(tab[0]))  # (all explained first; of those, the shortest table)
                    if best is None or key > best[0]:
                        best = (key, seed, model, tab, ev)
                _, seed, model, tab, ev = best
                sc = score(model, tab)
                params = sum(p.numel() for p in model.parameters())
                log(f"RESULT {name} dm weights {params} seed {seed} taught {ev:.3f} rows {len(tab[0])} | " +
                    " | ".join(f"{k} {v:.2f} sure {s[0]:.1f} sure-right {s[1]:.2f}" for k, v, s in sc))
            else:
                for width in a.widths:
                    rows = []
                    for seed in range(1):  # (one seed a size: the rivals are four models a task as it is)
                        torch.manual_seed(seed)
                        model = Rival(kind, len(syms), len(labels), width, a.layers)
                        teach_rival(model, X, Y, a.epochs, random.Random(seed))
                        _, ev, _ = answers(model, X, Y)
                        rows.append((ev, score(model)))
                    ev, sc = max(rows, key=lambda r: r[0])  # (the seed that explains the taught stories best)
                    params = sum(p.numel() for p in model.parameters())
                    log(f"RESULT {name} {kind}-{width} weights {params} taught {ev:.3f} | " + " | ".join(f"{k} {v:.2f}" for k, v, _ in sc))


if __name__ == "__main__":
    main()
