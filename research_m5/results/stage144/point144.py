"""Stage 144: a pointer that sees more.  The pointer of stage 141 judges a candidate by the two states of the cell
around it, and asks with the one state at the point.  Here the same pointer may be wider (--mid, --dim) and may see
the words before: the states of the cell after each of the --prev words that stand before the candidate, and before
the point.  The cell is frozen and is not run here: its states are kept by states144.py.

The mixture, the candidates and the aim of the teaching are those of stage 141 (point141.py).

    python point144.py teach --school S --dev D --probes school-probes.jsonl --plain P --head H [--mid 256 --dim 128 --prev 4]
    python point144.py read --states S --head H --out FILE.npy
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
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage141"))
import point141  # noqa: E402
import states144  # noqa: E402
from point141 import CANDS, LN2  # noqa: E402

HALF = math.log(0.5)


class Head(nn.Module):
    def __init__(self, hidden, mid=128, dim=64, prev=0):
        super().__init__()
        self.hidden, self.mid, self.dim, self.prev = hidden, mid, dim, prev
        self.q = nn.Sequential(nn.Linear((1 + prev) * hidden, mid), nn.Tanh(), nn.Linear(mid, dim))
        self.k = nn.Sequential(nn.Linear((2 + prev) * hidden, mid), nn.Tanh(), nn.Linear(mid, dim))
        self.none = nn.Linear((1 + prev) * hidden, 1)
        self.age = nn.Parameter(torch.zeros(1))
        nn.init.constant_(self.none.bias, 8.0)  # at first nearly all the weight is on "none of them"
        self.register_buffer("rank", torch.log(torch.arange(1, CANDS + 1, dtype=torch.float32)))

    def weigh(self, query, keys, which, there):
        """As point141.Pointer.weigh: the logarithms of the weights, [B, 1 + N]; column 0 is "none of them"."""
        scores = self.q(query) @ keys.t() / math.sqrt(self.dim)
        s = scores.gather(1, which) + self.age * self.rank[None, :which.shape[1]]
        s = s.masked_fill(~there, float("-inf"))
        return F.log_softmax(torch.cat([self.none(query), s], -1), -1)


def before_words(points, last, first, prev):
    """The states of the cell after the words last, last - 1, ... (prev of them), zeros where the word would stand
    before the word `first` (the first word of the page): [len(last), prev * H]."""
    hidden = points.table.shape[1]
    if prev == 0:
        return np.zeros((len(last), 0), dtype=np.float32)
    j = last[:, None] - np.arange(prev)[None, :]
    ok = j >= first[:, None]
    got = points.table[points.end_row[np.clip(j, 0, max(len(points.words) - 1, 0))]].astype(np.float32)
    return (got * ok[:, :, None]).reshape(len(last), prev * hidden)


def key_input(points, lo, hi, prev):
    """What the pointer sees of the words lo..hi-1: the states before and after each, and after the words before it."""
    w = np.arange(lo, hi)
    first = points.page_first[points.words[lo:hi]]
    return torch.from_numpy(np.concatenate([points.states(lo, hi).numpy(), before_words(points, w - 1, first, prev)], 1))


def query_input(points, pts, prev):
    """What the pointer asks with at the points: the state there and the states after the words before the point."""
    here = points.table[points.q_row[pts]].astype(np.float32)
    return torch.from_numpy(np.concatenate([here, before_words(points, points.before[pts] - 1, points.page_first[pts],
                                                                prev)], 1))


def keys_of(head, points, chunk=16384):
    """The keys of all the words of a text."""
    with torch.no_grad():
        return torch.cat([head.k(key_input(points, s, min(s + chunk, len(points.words)), head.prev))
                          for s in range(0, len(points.words), chunk)]) if len(points.words) else None


def weights_of(head, points, pts, made=None):
    """point141.weights_of for a Head."""
    lo, hi, which, there, lead, clen = points.candidates(pts)
    if hi > lo:
        keys = made[lo:hi] if made is not None else head.k(key_input(points, lo, hi, head.prev))
    else:
        keys = torch.zeros(1, head.dim)
    logw = head.weigh(query_input(points, pts, head.prev), keys, torch.from_numpy(which), torch.from_numpy(there))
    return logw, which + lo, there, lead, clen


def with_head(points, head, batch=512):
    """The log-probability of every byte of a text with the pointer."""
    made = keys_of(head, points)
    with torch.no_grad():
        out, _ = point141.with_pointer(points, lambda pts: weights_of(head, points, pts, made), batch)
    return out


def head_of(path):
    k = torch.load(path, weights_only=True, map_location="cpu")
    head = Head(k["hidden"], k.get("mid", 128), k.get("dim", 64), k.get("prev", 0))
    head.load_state_dict(k["model"])
    head.eval()
    return head, k


def dev_score(points, head, probes, batch=512):
    """As school142.dev_score: the share of dev answers written (with the sentence; with the page, where the page
    holds the answer; of both), the bits of an answer, the bits of a byte."""
    out = with_head(points, head, batch)
    got = {"sentence": [], "page": []}
    bits = []
    for p in probes:
        seg = out[p["at"]:p["at"] + p["length"]]
        if p["in_passage"]:
            got[p["cond"]].append(bool((seg > HALF).all()))
            bits.append(-seg.sum() / LN2)
    both = got["sentence"] + got["page"]
    share = lambda v: 100.0 * sum(v) / max(len(v), 1)
    return dict(sentence=share(got["sentence"]), page=share(got["page"]), both=share(both), answers=len(both),
                bits=float(np.mean(bits)), all=float(-out.mean() / LN2))


def teach(args):
    from cache114 import lm
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    school, dev, plain = states144.load(args.school), states144.load(args.dev), states144.load(args.plain)
    hidden = school.table.shape[1]
    head = Head(hidden, args.mid, args.dim, args.prev)
    with open(args.probes) as fh:
        dev_probes = [p for p in map(json.loads, fh) if p["split"] == "valid"]
    lm.log("POINT144 teach: a pointer of %d weights (mid %d, dim %d, %d words before); the school %d points, the dev "
           "part %d points and %d answers, plain text %d points" % (
               sum(p.numel() for p in head.parameters()), args.mid, args.dim, args.prev, len(school.at), len(dev.at),
               len(dev_probes), len(plain.at)))

    def tell(epoch, d):
        lm.log("epoch %d  dev: written with the sentence %.1f %%, with the page that holds the answer %.1f %%, of both "
               "%.1f %% of %d; an answer costs %.2f bits; all bytes %.4f bits" % (
                   epoch, d["sentence"], d["page"], d["both"], d["answers"], d["bits"], d["all"]))

    def keep(epoch, d):
        torch.save(dict(model=head.state_dict(), hidden=hidden, mid=args.mid, dim=args.dim, prev=args.prev,
                        epoch=epoch, dev=d), args.head + ".new")
        os.replace(args.head + ".new", args.head)

    os.makedirs(os.path.dirname(os.path.abspath(args.head)), exist_ok=True)
    best, best_epoch = None, 0
    opt = torch.optim.Adam(head.parameters(), lr=args.lr)
    school_blocks = np.arange(0, len(school.at) - args.batch + 1, args.batch)
    plain_blocks = np.arange(0, len(plain.at) - args.batch + 1, args.batch)
    n_plain = min(int(len(school_blocks) * args.plain_share), len(plain_blocks))
    total, done = args.epochs * (len(school_blocks) + n_plain), 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        head.train()
        order = [(school, s) for s in school_blocks] + [(plain, s) for s in rng.choice(plain_blocks, n_plain, replace=False)]
        got = {id(school): 0.0, id(plain): 0.0}
        for i in rng.permutation(len(order)):
            points, s = order[i]
            pts = np.arange(s, s + args.batch)
            for group in opt.param_groups:
                group["lr"] = args.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * done / total)))
            logw, _, _, lead, clen = weights_of(head, points, pts)
            gain = point141.gain_of(points, pts, logw, lead, clen)
            opt.zero_grad()
            (-gain.mean()).backward()
            nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            done += 1
            got[id(points)] += gain.sum().item()
        head.eval()
        d = dev_score(dev, head, dev_probes, args.batch)
        lm.log("epoch %d taught: %d blocks of the school (the pointer takes %.4f bits a point off), %d of plain text "
               "(%.4f) (%.0f s)" % (epoch, len(school_blocks), got[id(school)] / LN2 / (len(school_blocks) * args.batch),
                                   n_plain, got[id(plain)] / LN2 / max(n_plain * args.batch, 1), time.time() - t0))
        tell(epoch, d)
        if best is None or (d["both"], -d["bits"]) > (best["both"], -best["bits"]):
            best, best_epoch = d, epoch
            keep(epoch, d)
    lm.log("POINT144 teach done: kept epoch %d of %d (written %.1f %% of the dev answers, an answer costs %.2f bits, "
           "all bytes %.4f): %s" % (best_epoch, args.epochs, best["both"], best["bits"], best["all"], args.head))


def read(args):
    from cache114 import lm
    points = states144.load(args.states)
    head, _ = head_of(args.head)
    t0 = time.time()
    out = with_head(points, head, args.batch)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.save(args.out, out.astype(np.float32))
    lm.log("POINT144 %s reads %s: the cell %.4f bits a byte, with the pointer %.4f (%+.2f %%); %d points, %d of them "
           "words; the pointer took %.0f s" % (
               os.path.basename(args.head), os.path.basename(args.states.rstrip("/")), points.bits, -out.mean() / LN2,
               100 * (out.mean() / points.ll.mean() - 1), len(points.at), len(points.words), time.time() - t0))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    t = sub.add_parser("teach")
    t.add_argument("--school", required=True, help="the kept states of the taught part of the school")
    t.add_argument("--dev", required=True, help="the kept states of the dev part of the school")
    t.add_argument("--probes", required=True, help="school-probes.jsonl of stage 142")
    t.add_argument("--plain", required=True, help="the kept states of a piece of plain text")
    t.add_argument("--plain-share", type=float, default=0.5, help="blocks of plain text for a block of the school")
    t.add_argument("--mid", type=int, default=128)
    t.add_argument("--dim", type=int, default=64)
    t.add_argument("--prev", type=int, default=0, help="how many words before are seen")
    t.add_argument("--epochs", type=int, default=6)
    t.add_argument("--batch", type=int, default=512)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--head", required=True)
    r = sub.add_parser("read")
    r.add_argument("--states", required=True)
    r.add_argument("--head", required=True)
    r.add_argument("--batch", type=int, default=512)
    r.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    teach(args) if args.what == "teach" else read(args)


if __name__ == "__main__":
    main()
