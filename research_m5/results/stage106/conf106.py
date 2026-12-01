# the numbers behind every step of the long stories of held-out dreams: where the network is sure (FIXP or more) of a
# hidden number, how often it is right, and of the values that are not 0; and how many steps have every hidden number known
import sys, numpy as np, torch
sys.path.insert(0, sys.argv[4])
import intuit
torch.set_num_threads(4)
net = intuit.load(sys.argv[1]); d = np.load(sys.argv[2]); n = int(sys.argv[3])
x, num, ops, ks, tr, xl, trl = (d[k][-n:] for k in ("x", "num", "ops", "k", "tr", "xl", "trl"))
PR, TL = [], []
with torch.no_grad():
    for b in range(0, n, 50):
        sl = slice(b, b + 50)
        xb, nb, xlb = torch.from_numpy(x[sl]), torch.from_numpy(num[sl]), torch.from_numpy(xl[sl])
        po, pk, pt, ptl = net(xb, nb, xlb)
        S = torch.from_numpy(x[sl][..., 0].max((1, 2))).long()
        mk = (torch.arange(intuit.SMAX).view(1, -1) < S.view(-1, 1)).float().view(-1, intuit.SMAX, 1, 1)
        vv = ((xb[..., 0] > 0) | (torch.arange(xb.shape[2]).view(1, 1, -1) == 0)).float()
        vl = ((xlb[..., 0] > 0) | (torch.arange(xlb.shape[2]).view(1, 1, -1) == 0)).float()
        _, _, t3 = intuit.matched(po, pt, torch.from_numpy(ops[sl]).float(), torch.from_numpy(tr[sl]).long(), vv, mk, nb,
                                  ptl, torch.from_numpy(trl[sl]).long(), vl)
        PR.append(torch.softmax(ptl, -1).numpy()); TL.append(t3.numpy())
P, T = np.concatenate(PR), np.concatenate(TL)
valid = xl[..., 0] > 0
zero = intuit.code(0)
tau = float(sys.argv[5]) if len(sys.argv) > 5 else intuit.FIXP
for kind, sel in (("numeric", num == 1), ("words", num == 0)):
    lo = 1 if kind == "numeric" else 0
    allk = None
    for i in range(lo, 4):
        m = valid & sel[:, None, None] & (ks[:, None, None] > i)
        p, t = P[..., i, :][m], T[..., i][m]
        g, c = p.argmax(-1), p.max(-1)
        s = c >= tau
        nz = s & (g != zero)
        print(f"{kind} #{i}: steps {m.sum()}, right {np.mean(g == t):.3f} (most common {np.mean(t == np.bincount(t).argmax()):.3f}); "
              f"sure {s.mean():.3f}, right {np.mean(g[s] == t[s]) if s.any() else float('nan'):.3f}; "
              f"sure and not 0 {nz.mean():.3f}, right {np.mean(g[nz] == t[nz]) if nz.any() else float('nan'):.3f} (true not 0: {np.mean(t != zero):.2f})")
