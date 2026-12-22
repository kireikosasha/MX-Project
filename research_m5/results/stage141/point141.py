"""Stage 141: a pointer on top of a frozen cell -- a small taught part that, where a word may begin, chooses a word of
the page read so far.

The cell is a kept reader with its memories (stage 124); its weights are not touched.  It is run once over a text and
gives, for every place, the log-probability of the true byte and, where needed, its state.

A point is a place where a word may begin: the byte before it is not a byte of a word (a letter, a digit or a byte
of UTF-8).  The run of a point is the bytes of a word that follow it (none, if the next byte is not of a word); a word
is a run of 1..32 bytes.  At every point the candidates are the words before it on the same page (the last 256).  The
key of a candidate is the two states of the cell, before and after it, sent through a small layer; the query is the
state at the point, sent through another; their product plus a term for the age of the candidate is its weight, and
one more weight ("none of them") comes from the state.  What follows the point is then a mixture: either the cell
writes all of it, or a candidate is copied and after its end the cell writes on.  The probability of every byte the
point covers (the first 32 bytes of its run and the byte after) follows from the mixture by the rule of Bayes.  Where
no word begins, the byte is written by "none of them" alone and so pays for the weight given to the candidates: the
probabilities of all the bytes that could follow still sum to one (check141.py checks this by trying them all).

    python point141.py teach --keep CELL.keep --text enwik8 --cache C --foreign F --pieces 0 8 16 --head data/pointer.pt
    python point141.py read  --keep CELL.keep --text T --split test --cache C --foreign F --head data/pointer.pt \
        --out data/ll [--probes probes.jsonl]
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
sys.path.insert(0, os.path.join(HERE, "..", "stage123"))
sys.path.insert(0, os.path.join(HERE, "..", "stage120"))
sys.path.insert(0, os.path.join(HERE, "..", "stage116"))
sys.path.insert(0, os.path.join(HERE, "..", "stage114"))

MAXLEN, CANDS, MID, DIM = 32, 256, 128, 64
IS_WORD = np.zeros(256, dtype=bool)
for _b in range(256):
    IS_WORD[_b] = _b >= 0x80 or chr(_b).isalnum()
LN2 = math.log(2)


class Pointer(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.q = nn.Sequential(nn.Linear(hidden, MID), nn.Tanh(), nn.Linear(MID, DIM))
        self.k = nn.Sequential(nn.Linear(2 * hidden, MID), nn.Tanh(), nn.Linear(MID, DIM))
        self.none = nn.Linear(hidden, 1)
        self.age = nn.Parameter(torch.zeros(1))
        nn.init.constant_(self.none.bias, 8.0)  # at first nearly all the weight is on "none of them": the cell alone
        self.register_buffer("rank", torch.log(torch.arange(1, CANDS + 1, dtype=torch.float32)))

    def weigh(self, query, keys, which, there):
        """query [B, H]: the states at the points; keys [K, DIM]: the keys of some words, after their layer; which
        [B, N]: the row of keys of each candidate; there [B, N]: the candidate exists.  The logarithms of the weights,
        [B, 1 + N]: column 0 is "none of them"."""
        scores = self.q(query) @ keys.t() / math.sqrt(DIM)
        s = scores.gather(1, which) + self.age * self.rank[None, :which.shape[1]]
        s = s.masked_fill(~there, float("-inf"))
        return F.log_softmax(torch.cat([self.none(query), s], -1), -1)


class Points:
    """The points of a text: where they are, their runs, the words among them, the bytes each covers.  fill() adds
    what the cell gave: the log-probabilities of the covered bytes and the states."""

    def __init__(self, x, doc):
        n = len(x)
        w = IS_WORD[x]
        at = np.flatnonzero(~np.concatenate([[False], w[:-1]]))
        stops = np.concatenate([np.flatnonzero(~w), [n]])
        self.x, self.n, self.at = x, n, at
        self.run = stops[np.searchsorted(stops, at)] - at  # up to the first byte not of a word at or after the point
        self.span = np.minimum(self.run, MAXLEN)
        isw = (self.run >= 1) & (self.run <= MAXLEN) & (at + self.run <= n - 1)  # a word has a byte after it
        self.words = np.flatnonzero(isw)  # the points that are words, in order
        self.before = np.cumsum(isw) - isw  # how many words stand before each point
        self.ends = self.at[isw] + self.run[isw]  # the place after each word
        page = doc[self.at]
        first = np.flatnonzero(np.concatenate([[True], page[1:] != page[:-1]]))
        self.page_first = self.before[first][np.searchsorted(first, np.arange(len(self.at)), side="right") - 1]
        j = np.arange(MAXLEN + 1)[None, :]
        # the bytes a point covers: its run (the first MAXLEN) and one more, as far as the text goes
        self.inside = (j <= self.span[:, None]) & (self.at[:, None] + j <= n - 1)
        self.pos = np.minimum(self.at[:, None] + j, n - 1)
        self.bytes = np.where(self.inside, x[self.pos], 0).astype(np.uint8)

    def places(self):
        """Where the states of the cell are needed: at the points and after the words."""
        return np.unique(np.concatenate([self.at, self.ends]))

    def fill(self, ll, row=None, table=None):
        self.ll = ll
        step = np.where(self.inside, ll[self.pos], 0.0)
        self.cum = np.concatenate([np.zeros((len(self.at), 1)), np.cumsum(step, 1)], 1)  # the sum of the first k bytes
        self.bits = -ll.mean() / LN2
        if row is not None:
            self.table, self.q_row, self.end_row = table, row[self.at], row[self.ends]
            assert (self.q_row >= 0).all() and (self.end_row >= 0).all()
        del self.pos
        return self

    def states(self, lo, hi):
        """The states before and after the words lo..hi-1: [hi - lo, 2H]."""
        p = self.words[lo:hi]
        both = np.concatenate([self.table[self.q_row[p]], self.table[self.end_row[lo:hi]]], -1)
        return torch.from_numpy(both.astype(np.float32))

    def candidates(self, pts):
        """For the points pts (in order): the words lo..hi-1 they look at, which of them each candidate is (minus lo),
        whether it is there, how many of its first bytes are those the point covers, and its length."""
        nw = self.before[pts]
        lo, hi = max(int(nw.min()) - CANDS, 0), int(nw.max())
        cand = nw[:, None] - 1 - np.arange(CANDS)[None, :]
        there = cand >= self.page_first[pts][:, None]
        cand = np.clip(cand, lo, max(hi - 1, lo))
        if len(self.words):
            wp = self.words[np.minimum(cand, len(self.words) - 1)]
            lead = np.cumprod(self.bytes[wp] == self.bytes[pts][:, None, :], -1).sum(-1)
            clen = self.run[wp]
        else:
            lead, clen = np.zeros(cand.shape, np.int64), np.ones(cand.shape, np.int64)
        return lo, hi, cand - lo, there, lead, clen


def weights_of(head, points, pts, made=None):
    """The logarithms of the weights the pointer gives at the points pts, and what candidates() gave."""
    lo, hi, which, there, lead, clen = points.candidates(pts)
    if hi > lo:
        keys = made[lo:hi] if made is not None else head.k(points.states(lo, hi))
    else:
        keys = torch.zeros(1, DIM)
    query = torch.from_numpy(points.table[points.q_row[pts]].astype(np.float32))
    return head.weigh(query, keys, torch.from_numpy(which), torch.from_numpy(there)), which + lo, there, lead, clen


def gain_of(points, pts, logw, lead, clen):
    """The logarithm of what the mixture gives to the bytes each point covers over what the cell alone gives them.
    A candidate counts if it is the beginning of the run: its bytes then cost nothing, the cell writes the rest."""
    own = np.take_along_axis(points.cum[pts], clen, 1)
    back = np.where(lead >= clen, -own, -np.inf)
    terms = torch.cat([torch.zeros(len(pts), 1), torch.from_numpy(back).float()], 1)
    return torch.logsumexp(logw + terms, -1)


def byte_ll(points, pts, logw, lead, clen):
    """The log-probability the mixture gives to every byte the points pts cover: [B, MAXLEN + 1] (zeros beyond)."""
    logw = np.asarray(logw, dtype=np.float64)
    j = np.arange(MAXLEN + 2)[None, None, :]  # how many bytes are written
    cum = points.cum[pts]  # [B, MAXLEN + 2]
    stays = lead[:, :, None] >= np.minimum(j, clen[:, :, None])  # the candidate agrees with what is written
    own = np.take_along_axis(cum, clen, 1)[:, :, None]
    copied = np.where(j > clen[:, :, None], cum[:, None, :] - own, 0.0)  # what the cell wrote after the candidate ended
    part = np.where(stays, logw[:, 1:, None] + copied, -np.inf)  # [B, N, MAXLEN + 2]
    both = np.concatenate([logw[:, :1, None] + cum[:, None, :], part], 1)
    top = both.max(1, keepdims=True)
    s = (top + np.log(np.exp(both - top).sum(1, keepdims=True)))[:, 0, :]  # [B, MAXLEN + 2]
    return np.where(points.inside[pts], s[:, 1:] - s[:, :-1], 0.0)


def with_pointer(points, weigh, batch=512, watch=None):
    """The log-probability of every byte of the text with the pointer.  weigh(pts) gives (the logarithms of the
    weights [B, 1 + N], the candidates, which are there, lead, clen).  watch: places to tell about."""
    out = points.ll.copy()
    told = {}
    for s in range(0, len(points.at), batch):
        pts = np.arange(s, min(s + batch, len(points.at)))
        logw, cand, there, lead, clen = weigh(pts)
        logw = np.asarray(logw, dtype=np.float64)
        none = points.run[pts] == 0  # no word begins: the byte is written by "none of them"
        out[points.at[pts[none]]] = points.ll[points.at[pts[none]]] + logw[none, 0]
        rest = np.flatnonzero(~none)
        if len(rest):
            got = byte_ll(points, pts[rest], logw[rest], lead[rest], clen[rest])
            at = points.at[pts[rest]][:, None] + np.arange(MAXLEN + 1)[None, :]
            inside = points.inside[pts[rest]]
            out[at[inside]] = got[inside]
        if watch:
            for b in np.flatnonzero(np.isin(points.at[pts], watch)):
                order = np.argsort(-logw[b, 1:])[:min(3, int(there[b].sum()))]
                told[int(points.at[pts[b]])] = (math.exp(logw[b, 0]), [(int(cand[b, i]), math.exp(logw[b, 1 + i])) for i in order])
    return out, told


def cell_of(path):
    import foreign123
    k = torch.load(path, weights_only=True, map_location="cpu")
    assert k.get("foreign"), "the cell must be one taught with a foreign memory"
    model = foreign123.Reader(k["hidden"], closers=[p[1] for p in k["pairs"]], experts=foreign123.EXPERTS,
                              signals=foreign123.SIGNALS, size=k["size"], depth=k["depth"])
    model.load_state_dict(k["model"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, [tuple(p) for p in k["pairs"]], k["hidden"]


@torch.no_grad()
def run_cell(model, lesson, places, hidden, streams=16, steps=256, warm=2048):
    """second114.evaluate_stream with one thing more: the state the cell predicts from (what goes into its output
    layer) is kept at the given places.  Returns the log-probabilities of all the places, the row of each place in the
    table of the kept states (-1: not kept) and the table."""
    import foreign123
    n = lesson.n
    part = -(-n // streams)
    idx_all = torch.arange(streams)[:, None] * part - warm + torch.arange(part + warm)[None, :]
    ok_all = (idx_all >= 0) & (idx_all < n) & (torch.arange(part + warm)[None, :] >= warm)
    idx_all = idx_all.clamp(0, n - 1)
    ll_all = torch.zeros(n)
    row = torch.full((n,), -1, dtype=torch.long)
    row[torch.from_numpy(places)] = torch.arange(len(places))
    table = np.zeros((len(places), hidden), dtype=np.float16)
    grabbed = []
    hook = model.out.register_forward_pre_hook(lambda module, args: grabbed.append(args[0]))
    state = None
    for s in range(0, part + warm, steps):
        idx, ok = idx_all[:, s:s + steps], ok_all[:, s:s + steps]
        grabbed.clear()
        ll, _, state = foreign123.read(model, lesson, idx, state)
        assert len(grabbed) == 1 and grabbed[0].shape[:2] == idx.shape
        ll_all[idx[ok]] = ll.cpu()[ok]
        rows = row[idx[ok]]
        sel = rows >= 0
        table[rows[sel].numpy()] = grabbed[0][ok][sel].numpy().astype(np.float16)
    hook.remove()
    return ll_all.numpy().astype(np.float64), row.numpy(), table


def points_of(model, lesson, x, doc, hidden):
    t0 = time.time()
    points = Points(x, doc)
    points.fill(*run_cell(model, lesson, points.places(), hidden))
    points.seconds = time.time() - t0
    return points


def teach(args):
    import cache114 as cache
    import foreign123
    from cache114 import lm
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model, pairs, hidden = cell_of(args.keep)
    head = Pointer(hidden)
    lm.log("POINT141 teach: the cell %s (%d weights, frozen), the pointer %d weights" % (
        os.path.basename(args.keep), sum(p.numel() for p in model.parameters()), sum(p.numel() for p in head.parameters())))
    data = open(args.text, "rb").read()
    train_end, _, _ = cache.layout(data, "standard")
    begins = cache.doc_starts(data[:train_end])
    memory = foreign123.Foreign(args.foreign)
    opt = torch.optim.Adam(head.parameters(), lr=args.lr)
    size, done = int(args.size * cache.MB), 0
    for number, at in enumerate(args.pieces):
        t0 = time.time()
        view = cache.View(data, begins, int(at * cache.MB), size, train_end)
        lesson = foreign123.Lesson(view, foreign123.features(view, pairs, args.cache, foreign=memory))
        t1 = time.time()
        points = points_of(model, lesson, view.x, view.text.doc[view.skip:view.skip + view.size], hidden)
        del lesson, view
        lm.log("piece %g..%g MB: features %.0f s, the cell read it in %.0f s at %.4f bits; %d points, %d of them words" % (
            at, at + args.size, t1 - t0, points.seconds, points.bits, len(points.at), len(points.words)))
        blocks = np.arange(0, len(points.at) - args.batch + 1, args.batch)
        blocks = rng.permutation(blocks)[:args.blocks] if args.blocks else rng.permutation(blocks)
        got, got0, t2 = 0.0, 0.0, time.time()
        for i, s in enumerate(blocks):
            pts = np.arange(s, s + args.batch)
            frac = (number + i / len(blocks)) / len(args.pieces)
            for group in opt.param_groups:
                group["lr"] = args.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * frac)))
            logw, _, _, lead, clen = weights_of(head, points, pts)
            gain = gain_of(points, pts, logw, lead, clen)
            opt.zero_grad()
            (-gain.mean()).backward()
            nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            done += 1
            got += gain.sum().item()
            if (i + 1) % args.report == 0:
                lm.log("step %5d (%d of %d of the piece): over the last %d points the pointer takes %.4f bits a point "
                       "off (%.0f points a second)" % (done, i + 1, len(blocks), args.report * args.batch,
                                                      (got - got0) / LN2 / (args.report * args.batch),
                                                      (i + 1) * args.batch / (time.time() - t2)))
                got0 = got
        lm.log("piece %g..%g MB taught: %d points, the pointer takes %.4f bits a point off, %.4f bits a byte (%.0f s)" % (
            at, at + args.size, len(blocks) * args.batch, got / LN2 / max(len(blocks) * args.batch, 1),
            got / LN2 / max(len(blocks) * args.batch, 1) * len(points.at) / points.n, time.time() - t2))
        del points
    os.makedirs(os.path.dirname(os.path.abspath(args.head)), exist_ok=True)
    torch.save(dict(model=head.state_dict(), hidden=hidden, cell=os.path.basename(args.keep)), args.head + ".new")
    os.replace(args.head + ".new", args.head)
    lm.log("POINT141 teach done: %s" % args.head)


@torch.no_grad()
def read(args):
    import cache114 as cache
    import foreign123
    from cache114 import lm
    model, pairs, hidden = cell_of(args.keep)
    k = torch.load(args.head, weights_only=True, map_location="cpu")
    assert k["hidden"] == hidden
    head = Pointer(hidden)
    head.load_state_dict(k["model"])
    head.eval()
    data = open(args.text, "rb").read()
    memory = foreign123.Foreign(args.foreign)
    _, valid, test = cache.layout(data, "standard")
    lo, hi = valid if args.split == "valid" else test
    text = cache.Text(data[lo:hi])
    lesson = foreign123.Lesson(text, foreign123.split_features(args.cache, args.split, pairs, memory, text))
    points = points_of(model, lesson, text.x, text.doc, hidden)
    del lesson
    watch = {}
    if args.probes:
        with open(args.probes) as fh:
            watch = {p["at"]: p for p in map(json.loads, fh) if p["split"] == args.split}
    t0 = time.time()
    made = torch.cat([head.k(points.states(s, min(s + 65536, len(points.words))))
                      for s in range(0, len(points.words), 65536)]) if len(points.words) else None
    out, told = with_pointer(points, lambda pts: weights_of(head, points, pts, made), args.batch, list(watch))
    os.makedirs(args.out, exist_ok=True)
    library = os.path.basename(args.foreign.rstrip("/"))
    name = os.path.basename(args.keep)[:-len(".keep")]
    np.save(os.path.join(args.out, "%s__%s.%s.npy" % (name, library, args.split)), points.ll.astype(np.float32))
    np.save(os.path.join(args.out, "%s__%s+pointer.%s.npy" % (name, library, args.split)), out.astype(np.float32))
    nowords = points.run == 0
    paid = (points.ll[points.at[nowords]] - out[points.at[nowords]]).sum() / LN2 / points.n
    lm.log("POINT141 %s library %s reads %s %s: the cell %.4f bits a byte, with the pointer %.4f (%+.2f %%); %d points, "
           "%d of them words; where no word begins the pointer costs %.4f bits a byte of the text, where one begins it "
           "takes %.4f off; the pointer took %.0f s" % (
               os.path.basename(args.keep), library, os.path.basename(args.text), args.split, points.bits,
               -out.mean() / LN2, 100 * (out.mean() / points.ll.mean() - 1), len(points.at), len(points.words),
               paid, paid + (out.sum() - points.ll.sum()) / LN2 / points.n, time.time() - t0))
    word = lambda i: points.bytes[points.words[i], :points.run[points.words[i]]].tobytes().decode("utf-8", "replace")
    for cond in ("sentence", "page"):
        mine = [(watch[at], told[at]) for at in sorted(told) if watch[at]["cond"] == cond and watch[at]["form"] == "plain"]
        for p, (none, best) in mine[:args.show]:
            lm.log("   %s %-8s %s -> %s: none of them %.2f; %s" % (
                p["relation"], cond, p["sub"], p["obj"], none, ", ".join("%s %.2f" % (word(i), v) for i, v in best)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("teach", "read"))
    ap.add_argument("--keep", required=True, help="the kept cell")
    ap.add_argument("--text", required=True, help="a text of 10^8 bytes laid out as enwik8")
    ap.add_argument("--cache", required=True, help="the memory of the text")
    ap.add_argument("--foreign", required=True, help="the foreign tables of the text")
    ap.add_argument("--head", required=True, help="the file of the pointer")
    ap.add_argument("--pieces", nargs="+", type=float, default=[0, 8, 16], help="teach: where the pieces begin, MB")
    ap.add_argument("--size", type=float, default=8, help="teach: MB in a piece")
    ap.add_argument("--blocks", type=int, default=0, help="teach: blocks of points taught from a piece (0: all)")
    ap.add_argument("--batch", type=int, default=512, help="points in a block (they stand in a row in the text)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--report", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", choices=("valid", "test"), default="test")
    ap.add_argument("--out", default="", help="read: the folder for the log-probabilities")
    ap.add_argument("--probes", default="", help="read: probes.jsonl -- show what the pointer chooses at the answers")
    ap.add_argument("--show", type=int, default=12)
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    teach(args) if args.what == "teach" else read(args)


if __name__ == "__main__":
    main()
