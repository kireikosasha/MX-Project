"""The machine of a Dream Machine cell, printed (stage 109).

Teaches the cell of dmcell.py on one task and prints what is left after the hardening: the parts that move, every row
of the table used on the stories taught on (symbol, readings of the moving parts -> the action of every moving part),
and under every reading the answer shown. The parts that never move are left out: their readings never change.

    python dmshow.py FOLDER NAME [--bank count] [--seed 0] [--stories 2000] [--epochs 60]
"""
import argparse, os, random
import torch
import dmcell
from dmcell import COUNTERS, READ, LEVELS, CIRCLES, STATES, STEPS, TAPES, Cell, strict


def actions(model, x, r):
    """The action of every part in the rows (symbols x, readings r) of the hardened machine."""
    nc, nf = COUNTERS * model.AC, model.nf * model.AF
    with torch.no_grad():
        z = model.reader(torch.cat([model.emb(x), r], 1)) + model.lock
    act = torch.cat([z[:, :nc].view(-1, COUNTERS, model.AC).argmax(-1), z[:, nc:nc + nf].view(-1, model.nf, model.AF).argmax(-1),
                     z[:, nc + nf:].view(-1, TAPES, model.AT).argmax(-1)], 1)
    k = model.rows(x, r)
    for row, p, a in model.fixes:
        act[k == row, p] = a
    return act


def names(model, moving):
    """A letter for every moving part: counters A, B, ..; the others by what they are."""
    out, n = {}, 0
    for p in moving:
        kind = model.kind(p)
        out[p] = "ABCDEF"[p] if p < COUNTERS else f"{kind.split()[0]}{kind.split()[-1] if ' of ' in kind else ''}.{p}" if p < COUNTERS + model.nf else f"tape{p - COUNTERS - model.nf + 1}"
    return out


def reading(model, r, moving, name, syms):
    """The readings of the moving parts in words."""
    words, sizes = [], LEVELS + CIRCLES + STATES
    pairs = COUNTERS * (COUNTERS - 1) // 2
    base_f = COUNTERS * READ + 2 * pairs
    base_t = base_f + sum(sizes)
    V = len(syms)
    for p in moving:
        if p < COUNTERS:
            n = int(r[p * READ:(p + 1) * READ].sum())
            words.append(f"{name[p]}={n}{'+' if n == READ else ''}")
        elif p < COUNTERS + model.nf:
            q = p - COUNTERS
            off = base_f + sum(sizes[:q])
            words.append(f"{name[p]}={int(r[off:off + sizes[q]].argmax())}")
        else:
            off = base_t + (p - COUNTERS - model.nf) * (1 + 3 * V)
            t = r[off:off + 1 + 3 * V]
            sym = lambda v: syms[int(v.argmax())] if v.sum() > 0.5 else "-"
            words.append(f"{name[p]}: " + ("empty" if t[0] > 0.5 else f"last {sym(t[1:1 + V])}, before {sym(t[1 + V:1 + 2 * V])}, first {sym(t[1 + 2 * V:])}"))
    cs = [p for p in moving if p < COUNTERS]
    for a in range(len(cs)):
        for b in range(a + 1, len(cs)):
            i = [(x, y) for x in range(COUNTERS) for y in range(x + 1, COUNTERS)].index((cs[a], cs[b]))
            more, less = r[COUNTERS * READ + i] > 0.5, r[COUNTERS * READ + pairs + i] > 0.5
            words.append(f"{name[cs[a]]}{'>' if more else '<' if less else '='}{name[cs[b]]}")
    return ", ".join(words)


def action(model, p, a):
    if a == 0:
        return None
    if p < COUNTERS:
        return "to 0" if a == model.AC - 1 else f"{STEPS[a - 1]:+d}"
    if p < COUNTERS + model.nf:
        q = p - COUNTERS
        if q >= len(LEVELS) + len(CIRCLES):
            return f"to {a - 1}" if a - 1 < STATES[q - len(LEVELS) - len(CIRCLES)] else None
        return "to 0" if a == model.AF - 2 else "to the top" if a == model.AF - 1 else f"{STEPS[a - 1]:+d}"
    return ["", "write", "take the last", "take the first"][a]


def show(model, X, Y, syms, labels, log=print):
    moving = dmcell.prune(model, X, Y)
    name = names(model, moving)
    log("moving parts: " + (", ".join(f"{name[p]} ({model.kind(p)})" for p in moving) or "none"))
    model.eval()
    xs, rs, shown = [], [], {}
    with torch.no_grad():
        for b in range(0, len(X), 500):
            x, y = X[b:b + 500], Y[b:b + 500]
            _, _, r = model(x, hard=True, rows=True)
            ok = y >= 0
            xs.append(x[ok[:, 1:]])
            rs.append(r[:, :-1][ok[:, 1:]])
            for v, w in zip(r[ok], y[ok].tolist()):
                key = reading(model, v, moving, name, syms)
                shown.setdefault(key, {}).setdefault(w, 0)
                shown[key][w] += 1
    rows = torch.unique(torch.cat([torch.cat(xs).unsqueeze(1).float(), torch.cat(rs)], 1), dim=0)
    x, r = rows[:, 0].long(), rows[:, 1:]
    act = actions(model, x, r)
    lines = set()
    for i in range(len(rows)):
        does = [f"{name[p]} {action(model, p, int(act[i, p]))}" for p in moving if action(model, p, int(act[i, p]))]
        lines.add(f"  {syms[int(x[i])]:>8} | {reading(model, r[i], moving, name, syms) or '-':<40} -> {', '.join(does) or 'nothing'}")
    log(f"the table, {len(lines)} rows (symbol | readings -> actions):")
    for line in sorted(lines):
        log(line)
    log(f"the answer shown, {len(shown)} readings:")
    for key in sorted(shown):
        log(f"  {key or '-':<51} -> {labels[max(shown[key], key=shown[key].get)]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("name")
    ap.add_argument("--bank", default="count")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stories", type=int, default=2000)
    ap.add_argument("--longest", type=int, default=24)
    ap.add_argument("--epochs", type=int, default=60)
    a = ap.parse_args()
    torch.set_num_threads(1)
    syms, rule = strict.load(os.path.join(a.folder, a.name, "family.py"))
    data = dmcell.stories(rule, syms, a.stories, a.longest, random.Random(7))
    labels = sorted({y for _, ys in data for y in ys})
    X, Y = dmcell.tensors(data, {s: i for i, s in enumerate(syms)}, {l: i for i, l in enumerate(labels)})
    torch.manual_seed(a.seed)
    model = Cell(len(syms), len(labels), bank=a.bank)
    dmcell.teach_cell(model, X, Y, a.epochs, random.Random(a.seed))
    moving = dmcell.prune(model, X, Y)
    if dmcell.MEND <= dmcell.explained(model, X, Y)[0] < 100.0:
        dmcell.repair(model, X, Y, moving)
    print(f"{a.name}: {sum(p.numel() for p in model.parameters())} weights, bank {a.bank}, seed {a.seed}; the readings explain "
          f"{dmcell.explained(model, X, Y)[0]:.3f} % of the answers taught")
    show(model, X, Y, syms, labels)


if __name__ == "__main__":
    main()
