# how much the sketch knows about each number beyond its base rate: AUC of 'symbol moves number' on held-out dreams,
# after matching the hidden numbers; and trace accuracy against the always-the-most-common answer
import sys, numpy as np, torch
sys.path.insert(0, sys.argv[4] if len(sys.argv) > 4 else "/home/user/MX-Project/research_m5")
import intuit
torch.set_num_threads(2)
net = intuit.load(sys.argv[1])
d = np.load(sys.argv[2])
n = int(sys.argv[3])
x, num, ops, ks, tr = d["x"][-n:], d["num"][-n:], d["ops"][-n:], d["k"][-n:], d["tr"][-n:]
def auc(p, t):
    p, t = np.asarray(p), np.asarray(t).astype(bool)
    if t.all() or (~t).all(): return float("nan")
    r = p.argsort().argsort() + 1
    return (r[t].sum() - t.sum() * (t.sum() + 1) / 2) / (t.sum() * (~t).sum())
P, TO, TR, G = [], [], [], []
with torch.no_grad():
    for b in range(0, n, 100):
        xb, nb = torch.from_numpy(x[b:b + 100]), torch.from_numpy(num[b:b + 100])
        po, pk, pt = net(xb, nb)
        S = torch.from_numpy(x[b:b + 100][..., 0].max((1, 2))).long()
        mk = (torch.arange(intuit.SMAX).view(1, -1) < S.view(-1, 1)).float().view(-1, intuit.SMAX, 1, 1)
        vv = ((xb[..., 0] > 0) | (torch.arange(xb.shape[2]).view(1, 1, -1) == 0)).float()
        o2, t2 = intuit.matched(po, pt, torch.from_numpy(ops[b:b + 100]).float(), torch.from_numpy(tr[b:b + 100]).long(), vv, mk, nb)
        P.append(torch.sigmoid(po).numpy()); TO.append(o2.numpy()); TR.append(t2.numpy()); G.append(pt.argmax(-1).numpy())
P, TO, TR, G = map(np.concatenate, (P, TO, TR, G))
S = x[..., 0].max((1, 2))
touchP = 1 - np.prod(1 - P[..., 1:], -1)
touchT = TO[..., 1:].any(-1)
valid = x[..., 0] > 0
for kind, sel in (("numeric", num == 1), ("words", num == 0)):
    ps, ts = [], []
    for i in range(1 if kind == "numeric" else 0, 4):
        for q in np.nonzero(sel & (ks > i))[0]:
            ps += list(touchP[q, :S[q], i]); ts += list(touchT[q, :S[q], i])
    print(f"{kind}: numbers {'not shown' if kind == 'numeric' else 'all'}, pooled touch AUC {auc(ps, ts):.3f} over {len(ps)} cells")
    num_, den_ = 0.0, 0
    for i in range(1 if kind == "numeric" else 0, 4):
        ps1, ts1 = [], []
        for q in np.nonzero(sel & (ks > i))[0]:
            ps1 += list(touchP[q, :S[q], i]); ts1 += list(touchT[q, :S[q], i])
        a1 = auc(ps1, ts1)
        if a1 == a1:
            num_ += a1 * len(ps1); den_ += len(ps1)
    print(f"{kind}: within-slot touch AUC, weighted by cells {num_ / den_:.3f}")
    for i in range(4):
        ps, ts = [], []
        for q in np.nonzero(sel & (ks > i))[0]:
            ps += list(touchP[q, :S[q], i]); ts += list(touchT[q, :S[q], i])
        m = valid[sel & (ks > i)]
        g, t = G[sel & (ks > i)][..., i][m], TR[sel & (ks > i)][..., i][m]
        common = np.bincount(t).argmax() if len(t) else 0
        print(f"{kind} #{i}: dreams {np.sum(sel & (ks > i))}, touch AUC {auc(ps, ts):.3f} (touched {np.mean(ts):.2f}); "
              f"trace {np.mean(g == t):.3f} vs most common {np.mean(t == common):.3f}")
