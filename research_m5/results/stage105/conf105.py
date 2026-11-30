# precision and coverage of the numbers the network imagines behind steps, when it is sure, on held-out dreams
# (hidden numbers only: after the number shown when one is shown); values that are not 0 counted apart
import sys, numpy as np, torch
sys.path.insert(0, sys.argv[4])
import intuit
torch.set_num_threads(4)
net = intuit.load(sys.argv[1]); d = np.load(sys.argv[2]); n = int(sys.argv[3])
x, num, ops, ks, tr = d["x"][-n:], d["num"][-n:], d["ops"][-n:], d["k"][-n:], d["tr"][-n:]
PR, TR = [], []
with torch.no_grad():
    for b in range(0, n, 100):
        xb, nb = torch.from_numpy(x[b:b + 100]), torch.from_numpy(num[b:b + 100])
        po, pk, pt = net(xb, nb)
        S = torch.from_numpy(x[b:b + 100][..., 0].max((1, 2))).long()
        mk = (torch.arange(intuit.SMAX).view(1, -1) < S.view(-1, 1)).float().view(-1, intuit.SMAX, 1, 1)
        vv = ((xb[..., 0] > 0) | (torch.arange(xb.shape[2]).view(1, 1, -1) == 0)).float()
        _, t2 = intuit.matched(po, pt, torch.from_numpy(ops[b:b + 100]).float(), torch.from_numpy(tr[b:b + 100]).long(), vv, mk, nb)
        PR.append(torch.softmax(pt, -1).numpy()); TR.append(t2.numpy())
P, T = np.concatenate(PR), np.concatenate(TR)
valid = x[..., 0] > 0
zero = intuit.code(0)
for kind, sel in (("numeric", num == 1), ("words", num == 0)):
    lo = 1 if kind == "numeric" else 0
    for i in range(lo, 4):
        m = valid & sel[:, None, None] & (ks[:, None, None] > i)
        p, t = P[..., i, :][m], T[..., i][m]
        g, c = p.argmax(-1), p.max(-1)
        for tau in (0.9, 0.99):
            s = c >= tau
            nz = s & (g != zero)
            print(f"{kind} #{i} tau {tau}: sure on {s.mean():.2f} of steps, right {np.mean(g[s] == t[s]) if s.any() else float('nan'):.3f}; "
                  f"sure and not 0: {nz.mean():.3f}, right {np.mean(g[nz] == t[nz]) if nz.any() else float('nan'):.3f}; (true not 0: {np.mean(t != zero):.2f})")
