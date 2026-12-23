"""Stage 150: how much school the pointer needs.  The pointer of stage 146 (point146.py, unchanged: its form, its
search of the page, its aim) is taught from scratch on a share of the school: the blocks of the school are put in one
fixed random order and the first --share of them is the school, so a smaller school is a part of a bigger one.  The
chosen blocks are passed --passes times between two readings of the dev half, so that every school is taught by the
same number of steps (a half of the school twice, a quarter four times, an eighth eight times) and with the same
blocks of plain text for a step.  With --share 1 --passes 1 the teaching is that of point146.py, step for step.

    python teach150.py --counts C --school S [S ...] --dev D [D ...] --probes P [P ...] --plain T --like HEAD.pt
                       [--search] [--start N] [--prefix] [--relative] --share 0.5 --passes 2 --head OUT.pt

The pointer is kept as point146.py keeps it: point146.py read reads with it.
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage146"))
import point146  # noqa: E402
from point146 import LN2, Head, Words, counts_of, dev_probes, dev_score, point141, states144, weights_of  # noqa: E402

ORDER = 150  # the seed of the order the blocks of the school are taken in


def chosen(blocks, share):
    """The first share of the blocks in the fixed random order, in the order of the text."""
    if share >= 1:
        return blocks
    order = np.random.default_rng(ORDER).permutation(len(blocks))
    return [blocks[i] for i in sorted(order[:int(round(len(blocks) * share))])]


def teach(args):
    from cache114 import lm
    assert len(args.dev) == len(args.probes), "a file of answers for every dev part"
    assert 0 < args.share <= 1 and args.passes >= 1
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    counts = counts_of(args.counts)

    def load(folder):
        points = states144.load(folder)
        return points, Words(points, counts)

    schools = [load(f) for f in args.school]
    devs = [load(f) + (dev_probes(p),) for f, p in zip(args.dev, args.probes)]
    plain = load(args.plain)
    hidden = schools[0][0].table.shape[1]
    if args.like:
        like = torch.load(args.like, weights_only=True, map_location="cpu")
        args.mid, args.dim, args.prev = like.get("mid", 128), like.get("dim", 64), like.get("prev", 0)
    head = Head(hidden, args.mid, args.dim, args.prev, args.search, args.start, args.prefix, args.relative, args.after)

    def keep(epoch, ds):
        torch.save(dict(model=head.state_dict(), hidden=hidden, mid=args.mid, dim=args.dim, prev=args.prev,
                        search=args.search, start=args.start, prefix=args.prefix, relative=args.relative,
                        after=list(args.after), epoch=epoch, dev=ds), args.head + ".new")
        os.replace(args.head + ".new", args.head)

    os.makedirs(os.path.dirname(os.path.abspath(args.head)), exist_ok=True)
    best, best_epoch = None, 0
    opt = torch.optim.Adam(head.parameters(), lr=args.lr)
    texts = schools + [plain]
    school_blocks = [(i, b) for i, (s, _) in enumerate(schools)
                     for b in np.arange(0, len(s.at) - args.batch + 1, args.batch)]
    every = len(school_blocks)
    if args.blocks:
        school_blocks = [school_blocks[i] for i in sorted(rng.choice(len(school_blocks), args.blocks, replace=False))]
    school_blocks = chosen(school_blocks, args.share)
    plain_blocks = np.arange(0, len(plain[0].at) - args.batch + 1, args.batch)
    n_plain = min(int(len(school_blocks) * args.passes * args.plain_share), len(plain_blocks))
    lm.log("TEACH150 teach: a pointer of %d weights (mid %d, dim %d, %d words before); %d of the %d blocks of the "
           "schools (%d points of %s), passed %d times a round; the dev parts %s answers, plain text %d points" % (
               sum(p.numel() for p in head.parameters()), args.mid, args.dim, args.prev, len(school_blocks), every,
               len(school_blocks) * args.batch, " + ".join(str(len(s.at)) for s, _ in schools), args.passes,
               " + ".join(str(len(p)) for _, _, p in devs), len(plain[0].at)))
    total, done = args.epochs * (len(school_blocks) * args.passes + n_plain), 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        head.train()
        order = school_blocks * args.passes + [(len(schools), s) for s in rng.choice(plain_blocks, n_plain, replace=False)]
        got, seen = [0.0] * len(texts), [0] * len(texts)
        for i in rng.permutation(len(order)):
            which, s = order[i]
            points, words = texts[which]
            pts = np.arange(s, s + args.batch)
            for group in opt.param_groups:
                group["lr"] = args.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * done / total)))
            logw, _, _, lead, clen = weights_of(head, points, words, pts)
            gain = point141.gain_of(points, pts, logw, lead, clen)
            opt.zero_grad()
            (-gain.mean()).backward()
            nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            done += 1
            got[which] += gain.sum().item()
            seen[which] += len(pts)
        head.eval()
        ds = [dev_score(points, words, head, probes, args.batch) for points, words, probes in devs]
        lm.log("round %d taught: %d steps on the schools (the pointer takes %s bits a point off), %d on plain text "
               "(%.4f) (%.0f s)" % (
                   epoch, len(school_blocks) * args.passes,
                   " and ".join("%.4f" % (got[i] / LN2 / max(seen[i], 1)) for i in range(len(schools))),
                   n_plain, got[-1] / LN2 / max(seen[-1], 1), time.time() - t0))
        lm.log("round %d  dev: %s; on average written %.1f %%, an answer costs %.2f bits" % (
            epoch, "; ".join("%s: written %.1f %% of %d, an answer costs %.2f bits, all bytes %.4f bits" % (
                os.path.basename(f.rstrip("/")), d["written"], d["answers"], d["bits"], d["all"])
                for f, d in zip(args.dev, ds)),
            np.mean([d["written"] for d in ds]), np.mean([d["bits"] for d in ds])))
        mark = (np.mean([d["written"] for d in ds]), -np.mean([d["bits"] for d in ds]))
        if best is None or mark > best:
            best, best_epoch = mark, epoch
            keep(epoch, ds)
    lm.log("TEACH150 teach done: kept round %d of %d (written %.1f %% of the dev answers on average, an answer costs "
           "%.2f bits): %s" % (best_epoch, args.epochs, best[0], -best[1], args.head))


def main():
    t = argparse.ArgumentParser()
    t.add_argument("--counts", required=True, help="the word counts of the taught part of enwik8")
    t.add_argument("--school", nargs="+", required=True, help="the kept states of the taught parts of the schools")
    t.add_argument("--dev", nargs="+", required=True, help="the kept states of the dev parts")
    t.add_argument("--probes", nargs="+", required=True, help="where the answers of each dev part stand")
    t.add_argument("--plain", required=True, help="the kept states of a piece of plain text")
    t.add_argument("--plain-share", type=float, default=0.5, help="steps on plain text for a step on the schools")
    t.add_argument("--share", type=float, default=1.0, help="the share of the blocks of the schools that is the school")
    t.add_argument("--passes", type=int, default=1, help="how many times the chosen blocks are passed in a round")
    t.add_argument("--blocks", type=int, default=0, help="a trial: only so many blocks of the schools, picked at random")
    t.add_argument("--like", help="a pointer of stage 144: its form (mid, dim, words before) is taken")
    t.add_argument("--mid", type=int, default=128)
    t.add_argument("--dim", type=int, default=64)
    t.add_argument("--prev", type=int, default=0)
    t.add_argument("--search", action="store_true")
    t.add_argument("--start", type=int, default=0)
    t.add_argument("--prefix", action="store_true")
    t.add_argument("--relative", action="store_true")
    t.add_argument("--after", type=int, nargs="*", default=[])
    t.add_argument("--epochs", type=int, default=6, help="rounds: the dev half is read after each")
    t.add_argument("--batch", type=int, default=512)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--head", required=True)
    teach(t.parse_args())


if __name__ == "__main__":
    main()
