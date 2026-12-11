"""How often the rivals are wrong when they are sure (stage 109, after the test run).

The cell of dmcell.py says of every answer whether it is sure of it, and gives its reason: the machine explains all it
was taught, and every row of the table used on the way was used on the stories taught on. An LSTM and a transformer
have no such word. The usual stand-in is the probability the network gives its own answer, so here a rival is 'sure'
of an answer it gives with a probability of at least 0.99.

The rivals are taught exactly as in dmcell.py (the same stories, seeds, sizes: the same networks) and asked the same
tests. Of every test the script prints: the share of answers right, how many answers are sure, how many of the sure
ones are wrong. With --logs it also reads how many answers the cell was sure of on the same test and counts the wrong
ones among as many answers of the rival, its most sure ones.

    python rivalsure.py FOLDER [NAMES ...] [--logs results/stage109/logs/formal] [--widths 48 128] [--device cpu]
"""
import argparse, itertools, os, random, re
import torch
import dmcell
from dmcell import Rival, stories, tensors, ends, teach_rival, strict

LEVELS = (0.9, 0.99, 0.999)


def asked(model, X, Y, part):
    """Of every story of a test: whether the last answer is right, and the probability the network gives it."""
    hit, prob = [], []
    dev = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        for b in range(0, len(X), part):
            x, y = X[b:b + part], Y[b:b + part]
            p = torch.softmax(model(x.to(dev)).cpu().double(), -1)
            n = (y != -1).sum(1) - 1
            idx = torch.arange(len(x))
            top, g = p[idx, n].max(-1)
            hit.append(g == y[idx, n])
            prob.append(top)
    return torch.cat(hit), torch.cat(prob)


def cell_sure(folder, name):
    """From the log of the test run: of every test, the share of answers the cell was sure of."""
    path = os.path.join(folder, name + ".log")
    if not os.path.exists(path):
        return {}
    for line in open(path):
        if line.startswith(f"RESULT {name} dm "):
            return {k: float(s) for k, s in re.findall(r"\| (\S+) [\d.]+ sure ([\d.]+)", line)}
    return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("names", nargs="*")
    ap.add_argument("--logs", default=None, help="the logs of the test run of the same folder")
    ap.add_argument("--kinds", nargs="*", default=["lstm", "transformer"])
    ap.add_argument("--stories", type=int, default=2000)
    ap.add_argument("--longest", type=int, default=24)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--widths", type=int, nargs="*", default=[48, 128])
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--long", type=int, default=60)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    log = lambda *x: print(*x, flush=True)
    names = sorted(d for d in os.listdir(a.folder) if os.path.exists(os.path.join(a.folder, d, "family.py")))
    for name in [n for n in names if not a.names or n in a.names]:
        syms, rule = strict.load(os.path.join(a.folder, name, "family.py"))
        data = stories(rule, syms, a.stories, a.longest, random.Random(7))  # (from here to T: as main() of dmcell.py)
        labels = sorted({y for _, ys in data for y in ys})
        sid, lid = {s: i for i, s in enumerate(syms)}, {l: i for i, l in enumerate(labels)}
        X, Y = tensors(data, sid, lid)
        short = {2: 14, 3: 9, 4: 8, 5: 7, 6: 7, 7: 6, 8: 6}.get(len(syms), 5)
        tests = {f"every<={short}": [(list(w), rule(w)) for n in range(1, short + 1) for w in itertools.product(syms, repeat=n)]}
        rs = random.Random(5)
        for L in (100, 500):
            tests[f"alive{L}"] = [(w, rule(w)) for w in (strict.alive(rule, syms, L, rs) for _ in range(a.long))]
        T = {k: ends(ws, sid, lid) for k, ws in tests.items()}
        cell = cell_sure(a.logs, name) if a.logs else {}
        for kind in a.kinds:
            for width in a.widths:
                torch.manual_seed(0)
                model = Rival(kind, len(syms), len(labels), width, a.layers).to(a.device)
                teach_rival(model, X, Y, a.epochs, random.Random(0))
                out = []
                for k, (Xt, Yt) in T.items():
                    hit, prob = asked(model, Xt, Yt, 2000 if k.startswith("every") else 60)
                    s = f"{k} n {len(hit)} right {100 * hit.float().mean().item():.2f}"
                    for lv in LEVELS:
                        sure = prob >= lv
                        s += f" sure{lv} {int(sure.sum())} wrong {int((sure & ~hit).sum())}"
                    if k in cell:
                        m = round(cell[k] * len(hit) / 100)
                        top = prob.argsort(descending=True)[:m]
                        s += f" most-sure {m} wrong {int((~hit[top]).sum())}"
                    out.append(s)
                log(f"SURE {name} {kind}-{width} | " + " | ".join(out))


if __name__ == "__main__":
    main()
