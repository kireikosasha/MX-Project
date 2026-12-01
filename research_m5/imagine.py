"""Imagination of the hidden state, given a guess of the structure (stage 107).

Stages 104-106: a network that reads the stories of a rule and must say at once what the rule is made of and what its
hidden numbers hold after every step learns only what is shown. The values of the hidden numbers stay at their most
common value, three times over. Yet stage 105 measured what those values are worth: given them on every step of what
was heard, the solver finds in seconds 6 of the 7 dream programs it missed in three minutes.

A person does it in two moves: a guess of what the rule is made of ('this symbol puts one in, that one takes one out if
there is any'), then running that guess in the head along the stories ('now there are three in the barrel'). The second
move is learnt here on its own. The network is given the structure: for every symbol, the moves it makes on every number
(the sketch of intuit.py, in the solver's order of the numbers, so every number has a name). It reads the stories with
their answers and says the value of every number after every step. Where the values come from (the true sketch, the
sketch of intuit.py, the structure of a program the solver found on short beginnings) is the other move.

    python imagine.py teach --data D0.npz D1.npz ... --out imagine.pt   # dreams of intuit.py (with long stories)
"""
import argparse, sys, time
import numpy as np

import intuit
from intuit import SMAX, KMAX, NOPS, NV, WORDS, VMIN, VMAX


def network(h=128):
    import torch
    import torch.nn as nn

    class Imagine(nn.Module):
        """Every story is read by a GRU both ways. At every step the network sees the symbol, what is shown and how it
        changed, and the row of the given sketch for that symbol (its moves on every number). After every step it says
        the value of every number."""

        def __init__(self):
            super().__init__()
            self.sym = nn.Embedding(SMAX + 1, 16)
            self.num = nn.Embedding(VMAX - VMIN + 4, 24)
            self.word = nn.Embedding(WORDS + 1, 24)
            self.ch = nn.Embedding(20, 16)
            self.row = nn.Linear(KMAX * NOPS + KMAX * (KMAX + 1), 48)  # (the moves, and what a term reads: stage 108)
            self.gru = nn.GRU(16 + 24 + 16 + 48 + 1, h, num_layers=2, batch_first=True, bidirectional=True)
            self.out = nn.Sequential(nn.Linear(2 * h, h), nn.ReLU(), nn.Linear(h, KMAX * NV))

        def forward(self, x, numeric, sk, tm=None):
            """x: (B, N, L, 3) stories; numeric: (B,); sk: (B, SMAX, KMAX, NOPS) the moves given (0..1); tm: (B, SMAX,
            KMAX, KMAX + 1) the numbers a term reads (intuit.terms_of), or none given."""
            B, N, L, _ = x.shape
            x = x.long()
            num = numeric.long().view(B, 1, 1).expand(B, N, L)
            nm = num.unsqueeze(-1).float()
            val = self.num(x[..., 1]) * nm + self.word(x[..., 1].clamp(max=WORDS)) * (1 - nm)
            ch = self.ch(x[..., 2] + 10 * (1 - num))
            tm = sk.new_zeros(B, SMAX, KMAX, KMAX + 1) if tm is None else tm
            W = KMAX * NOPS + KMAX * (KMAX + 1)
            rows = torch.cat([sk.reshape(B, SMAX, -1), tm.reshape(B, SMAX, -1)], -1)
            rows = torch.cat([sk.new_zeros(B, 1, W), rows], 1)  # (symbol 0: none)
            r = self.row(torch.gather(rows, 1, x[..., 0].view(B, N * L, 1).expand(-1, -1, W)).view(B, N, L, -1))
            seq = torch.cat([self.sym(x[..., 0]), val, ch, r, nm], -1).view(B * N, L, -1)
            hs, _ = self.gru(seq)
            return self.out(hs).view(B, N, L, KMAX, NV)

    return Imagine()


def load(path):
    import torch
    d = torch.load(path, map_location="cpu")
    net = network(d["h"])
    net.load_state_dict(d["state"])
    net.eval()
    return net


def teach(paths, out, epochs=2, batch=64, lr=2e-3, h=128, log=print, device="cpu", noise=0.0):
    """Taught on the long stories of the dreams (and the short ones), with the true sketch; with noise, every move of
    the sketch given is flipped with that chance (so a sketch that is not quite right can be read too)."""
    import torch
    torch.manual_seed(0)
    d = intuit.load_data(paths)
    n = len(d["k"])
    val, tr_idx = np.arange(n - 2000, n), np.arange(n - 2000)
    net = network(h).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    steps = epochs * (len(tr_idx) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    rng = np.random.default_rng(0)
    t0, step = time.time(), 0

    def run(idx, train):
        xl = torch.from_numpy(d["xl"][idx]).to(device)
        num = torch.from_numpy(d["num"][idx]).to(device)
        sk = torch.from_numpy(d["ops"][idx]).float().to(device)
        if train and noise:
            flip = (torch.rand_like(sk) < noise).float()
            sk = sk * (1 - flip) + (1 - sk) * flip
        trl = torch.from_numpy(d["trl"][idx]).long().to(device)
        tm = torch.from_numpy(d["tm"][idx]).float().to(device) if "tm" in d else None
        p = net(xl, num, sk, tm)
        valid = ((xl[..., 0] > 0) | (torch.arange(xl.shape[2], device=device).view(1, 1, -1) == 0)).float()
        ce = torch.nn.functional.cross_entropy(p.reshape(-1, NV), trl.reshape(-1), reduction="none").view(trl.shape)
        return (ce * valid.unsqueeze(-1)).sum() / valid.sum() / KMAX, p, trl, valid
    for ep in range(epochs):
        perm = rng.permutation(tr_idx)
        net.train()
        for b in range(0, len(perm) - batch + 1, batch):
            loss = run(perm[b:b + batch], True)[0]
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            if step % 200 == 0:
                log(f"epoch {ep} step {step}/{steps} loss {loss.item():.4f} ({time.time() - t0:.0f} s)")
        net.eval()
        with torch.no_grad():
            log(f"epoch {ep}: held out " + report(d, val, run))
        torch.save({"state": {k: v.cpu() for k, v in net.state_dict().items()}, "h": h}, out)
    return net


def report(d, idx, run, sure=0.95):
    """Of the numbers not shown (all of them under words): how often the value said is right, against the most common
    value; on how many steps it is sure of a value that is not 0, and how often that is right."""
    import torch
    P, T, V = [], [], []
    for b in range(0, len(idx), 100):
        _, p, t, v = run(idx[b:b + 100], False)
        P.append(torch.softmax(p, -1).cpu().numpy()); T.append(t.cpu().numpy()); V.append(v.cpu().numpy() > 0)
    P, T, V = np.concatenate(P), np.concatenate(T), np.concatenate(V)
    num, ks, zero = d["num"][idx], d["k"][idx], intuit.code(0)
    xs = d["xl"][idx][..., 0] > 0
    out = []
    for kind, sel, lo in (("num", num == 1, 1), ("words", num == 0, 0)):
        for i in range(lo, KMAX):
            m = xs & sel[:, None, None] & (ks[:, None, None] > i)
            if not m.any():
                continue
            p, t = P[..., i, :][m], T[..., i][m]
            g, c = p.argmax(-1), p.max(-1)
            nz = (c >= sure) & (g != zero)
            out.append(f"{kind}#{i} right {np.mean(g == t):.3f} (common {np.mean(t == np.bincount(t).argmax()):.3f}) "
                       f"sure-not-0 {nz.mean():.3f} right {np.mean(g[nz] == t[nz]) if nz.any() else float('nan'):.3f}")
    return " | ".join(out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd")
    t = sub.add_parser("teach")
    t.add_argument("--data", nargs="+")
    t.add_argument("--out", default="imagine.pt")
    t.add_argument("--epochs", type=int, default=2)
    t.add_argument("--hidden", type=int, default=128)
    t.add_argument("--batch", type=int, default=64)
    t.add_argument("--lr", type=float, default=2e-3)
    t.add_argument("--noise", type=float, default=0.0)
    t.add_argument("--device", default="cpu")
    a = ap.parse_args()
    if a.cmd == "teach":
        teach(a.data, a.out, a.epochs, a.batch, a.lr, a.hidden, lambda *x: print(*x, flush=True), a.device, a.noise)


if __name__ == "__main__":
    main()
