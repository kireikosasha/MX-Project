"""Stage 145: the pointer of stage 144 taught in several schools at once.  The pointer, its mixture and the aim of the
teaching are those of stage 144 (point144.py, unchanged); here the taught text may be several kept texts (--school),
and the epoch is chosen by several dev parts (--dev with --probes): the mean of the shares of their answers written,
then the mean of the bits of an answer.  The cell is frozen and is not run: its states are kept by states144.py.

    python point145.py teach --like HEAD.pt --school S [S ...] --dev D [D ...] --probes P [P ...] --plain T --head OUT.pt

A pointer is read with stage 144's program: python ../stage144/point144.py read --states S --head H --out FILE.npy
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage144"))
sys.path.insert(0, os.path.join(HERE, "..", "stage141"))
import point141  # noqa: E402
import point144  # noqa: E402
import states144  # noqa: E402
from point144 import HALF, LN2  # noqa: E402


def dev_probes(path):
    """The answers an epoch is chosen by: the dev part of a school whose page holds the answer."""
    with open(path) as fh:
        return [p for p in map(json.loads, fh)
                if p["split"] == "valid" and p.get("part", "dev") == "dev" and p["in_passage"]]


def dev_score(points, head, probes, batch=512):
    out = point144.with_head(points, head, batch)
    written, bits = [], []
    for p in probes:
        seg = out[p["at"]:p["at"] + p["length"]]
        written.append(bool((seg > HALF).all()))
        bits.append(-seg.sum() / LN2)
    return dict(written=100.0 * float(np.mean(written)), bits=float(np.mean(bits)), answers=len(probes),
                all=float(-out.mean() / LN2))


def teach(args):
    from cache114 import lm
    assert len(args.dev) == len(args.probes), "a file of answers for every dev part"
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    like = torch.load(args.like, weights_only=True, map_location="cpu")
    mid, dim, prev = like.get("mid", 128), like.get("dim", 64), like.get("prev", 0)
    schools = [states144.load(f) for f in args.school]
    devs = [(states144.load(f), dev_probes(p)) for f, p in zip(args.dev, args.probes)]
    plain = states144.load(args.plain)
    hidden = schools[0].table.shape[1]
    head = point144.Head(hidden, mid, dim, prev)
    lm.log("POINT145 teach: a pointer of %d weights (mid %d, dim %d, %d words before; the form of %s); the schools %s "
           "points, the dev parts %s answers, plain text %d points" % (
               sum(p.numel() for p in head.parameters()), mid, dim, prev, args.like,
               " + ".join(str(len(s.at)) for s in schools), " + ".join(str(len(p)) for _, p in devs), len(plain.at)))

    def score():
        return [dev_score(points, head, probes, args.batch) for points, probes in devs]

    def tell(epoch, ds):
        lm.log("epoch %d  dev: %s; on average written %.1f %%, an answer costs %.2f bits" % (
            epoch, "; ".join("%s: written %.1f %% of %d, an answer costs %.2f bits, all bytes %.4f bits" % (
                os.path.basename(f.rstrip("/")), d["written"], d["answers"], d["bits"], d["all"])
                for f, d in zip(args.dev, ds)),
            np.mean([d["written"] for d in ds]), np.mean([d["bits"] for d in ds])))

    def keep(epoch, ds):
        torch.save(dict(model=head.state_dict(), hidden=hidden, mid=mid, dim=dim, prev=prev, epoch=epoch, dev=ds),
                   args.head + ".new")
        os.replace(args.head + ".new", args.head)

    os.makedirs(os.path.dirname(os.path.abspath(args.head)), exist_ok=True)
    best, best_epoch = None, 0
    opt = torch.optim.Adam(head.parameters(), lr=args.lr)
    school_blocks = [(s, b) for s in schools for b in np.arange(0, len(s.at) - args.batch + 1, args.batch)]
    plain_blocks = np.arange(0, len(plain.at) - args.batch + 1, args.batch)
    n_plain = min(int(len(school_blocks) * args.plain_share), len(plain_blocks))
    total, done = args.epochs * (len(school_blocks) + n_plain), 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        head.train()
        order = school_blocks + [(plain, s) for s in rng.choice(plain_blocks, n_plain, replace=False)]
        got = {id(s): 0.0 for s in schools + [plain]}
        for i in rng.permutation(len(order)):
            points, s = order[i]
            pts = np.arange(s, s + args.batch)
            for group in opt.param_groups:
                group["lr"] = args.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * done / total)))
            logw, _, _, lead, clen = point144.weights_of(head, points, pts)
            gain = point141.gain_of(points, pts, logw, lead, clen)
            opt.zero_grad()
            (-gain.mean()).backward()
            nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            done += 1
            got[id(points)] += gain.sum().item()
        head.eval()
        ds = score()
        lm.log("epoch %d taught: %d blocks of the schools (the pointer takes %s bits a point off), %d of plain text "
               "(%.4f) (%.0f s)" % (
                   epoch, len(school_blocks),
                   " and ".join("%.4f" % (got[id(s)] / LN2 / max(len(s.at) // args.batch * args.batch, 1)) for s in schools),
                   n_plain, got[id(plain)] / LN2 / max(n_plain * args.batch, 1), time.time() - t0))
        tell(epoch, ds)
        mark = (np.mean([d["written"] for d in ds]), -np.mean([d["bits"] for d in ds]))
        if best is None or mark > best:
            best, best_epoch = mark, epoch
            keep(epoch, ds)
    lm.log("POINT145 teach done: kept epoch %d of %d (written %.1f %% of the dev answers on average, an answer costs "
           "%.2f bits): %s" % (best_epoch, args.epochs, best[0], -best[1], args.head))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    t = sub.add_parser("teach")
    t.add_argument("--like", required=True, help="a pointer of stage 144: its form (mid, dim, words before) is taken")
    t.add_argument("--school", nargs="+", required=True, help="the kept states of the taught parts of the schools")
    t.add_argument("--dev", nargs="+", required=True, help="the kept states of the dev parts")
    t.add_argument("--probes", nargs="+", required=True, help="where the answers of each dev part stand")
    t.add_argument("--plain", required=True, help="the kept states of a piece of plain text")
    t.add_argument("--plain-share", type=float, default=0.5, help="blocks of plain text for a block of the schools")
    t.add_argument("--epochs", type=int, default=6)
    t.add_argument("--batch", type=int, default=512)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--head", required=True)
    args = ap.parse_args()
    teach(args)


if __name__ == "__main__":
    main()
