"""Stage 148: the pointer reads the found place again.  The pointer of stage 146 (the first reading: a search of the
page and one comparison of states) says where on the page it would copy from, and puts the first word of the answer
among its first choices far more often than first.  Here, where it gives the candidates real weight (--tau), the run
of --width words of the page that holds the most of this weight is read again by a small reader that goes over these
words in both directions: for every word it gets the states of the cell before and after it (--raw; else the key the
first reading made), the numbers of the search, what the first reading asked with and the weight the first reading
gave; it may also compare every word with the words of the line of the point (--attend N).  It corrects the weights
of these words and of "none of them".  The first reading is frozen; the mixture, the candidates and the aim of the
teaching are those of every pointer since stage 141 (point141.py); the cell is not run: its states are kept by
states144.py.  Nothing the cell saw after the point is used: the words of the run stand before the point.

    python point148.py collect --first HEAD.pt --counts C --states S --out CACHE.npz [--tau 0.2 --width 48 --share 1]
    python point148.py teach --first HEAD.pt --counts C --school S [S ...] --school-cache C [C ...]
                             --plain P --plain-cache C --dev D [D ...] --dev-cache C [C ...] --probes P [P ...]
                             --out AGAIN.pt [--raw] [--attend N] [--hidden H] [--layers L]
    python point148.py read --first HEAD.pt --again AGAIN.pt --counts C --states S --out LL.npy
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
for stage in ("stage146", "stage144", "stage141"):
    sys.path.insert(0, os.path.join(HERE, "..", stage))
import point141  # noqa: E402
import point144  # noqa: E402
import point146 as P  # noqa: E402
import states144  # noqa: E402
from point141 import MAXLEN  # noqa: E402
from point144 import HALF, LN2  # noqa: E402


class Again(nn.Module):
    """The second reading of a run of words."""

    def __init__(self, dim, nf, state, width=48, hidden=64, kd=48, qd=32, fd=16, layers=1, raw=False, attend=0):
        """state: the width of the cell's state.  raw: the words are given by the states of the cell before and
        after them (else by the keys the first reading made).  attend: how many words of the line of the point (the
        question) every word of the run is compared with (0: none)."""
        super().__init__()
        self.shape = dict(dim=dim, nf=nf, state=state, width=width, hidden=hidden, kd=kd, qd=qd, fd=fd, layers=layers,
                          raw=raw, attend=attend)
        self.width, self.raw, self.attend, self.kd = width, raw, attend, kd
        self.kp, self.qp, self.fp = nn.Linear(2 * state if raw else dim, kd), nn.Linear(dim, qd), nn.Linear(nf, fd)
        gin = kd + qd + fd + 2
        if attend:
            self.lp = nn.Linear(state, kd)
            gin += 2 * kd + 1
        self.gru = nn.GRU(gin, hidden, num_layers=layers, batch_first=True, bidirectional=True)
        self.out, self.none = nn.Linear(2 * hidden, 1), nn.Linear(2 * hidden, 1)
        for lin in (self.out, self.none):  # at first the second reading changes nothing
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)

    def forward(self, keys, feats, asked, scores, there, line=None, line_on=None):
        """keys [A, W, dim or 2 * state], feats [A, W, nf], asked [A, dim], scores [A, W]: the logarithms of the first
        weights, there [A, W]; line [A, L, state], line_on [A, L]: the words of the line of the point.  The words
        come latest first; the reader goes over them in the order of the text and back."""
        on = there.float()[..., None]
        k = torch.tanh(self.kp(keys))
        parts = [k, torch.tanh(self.qp(asked))[:, None, :].expand(-1, keys.shape[1], -1), torch.tanh(self.fp(feats)),
                 (scores.clamp(min=-20.0) / 10.0)[..., None], on]
        if self.attend:  # every word of the run looks at the words of the line
            l = torch.tanh(self.lp(line))
            sim = (k @ l.transpose(1, 2) / math.sqrt(self.kd)).masked_fill(~line_on[:, None, :], -1e9)
            has = line_on.any(1).float()[:, None, None]
            got = (torch.softmax(sim, -1) @ l) * has
            parts += [got, k * got, sim.max(-1, keepdim=True).values.clamp(min=-20.0) * has]
        x = torch.cat(parts, -1) * on
        h = self.gru(x.flip(1))[0].flip(1)
        pooled = (h * on).sum(1) / on.sum(1).clamp(min=1.0)
        return self.out(h).squeeze(-1) * on.squeeze(-1), self.none(pooled).squeeze(-1)


def raw_states(points, w):
    """The states of the cell before and after the words w (any shape): [..., 2 * H]."""
    w = np.clip(w, 0, max(len(points.words) - 1, 0))
    return np.concatenate([points.table[points.q_row[points.words[w]]], points.table[points.end_row[w]]], -1).astype(np.float32)


def line_states(points, words, pts, many):
    """The states of the cell after the first `many` words of the line of each point that stand before the point:
    [B, many, H] and which of them are there [B, many]."""
    w = words.line[pts][:, None] + np.arange(many)[None, :]
    on = w < points.before[pts][:, None]
    got = points.table[points.end_row[np.clip(w, 0, max(len(points.words) - 1, 0))]].astype(np.float32)
    return got * on[..., None], on


def first_reading(first, points, words, pts, made):
    """What point146.weights_of computes, in pieces: the score of "none of them" [B], of the candidates [B, N] (-inf
    where there is none), what the pointer asked with [B, dim], the numbers of the search [B, N, nf], the candidates
    as words of the text [B, N], there, lead, clen."""
    lo, hi, which, there, lead, clen = points.candidates(pts)
    if hi > lo and made is not None:
        keys, later = made[0][lo:hi], [k[lo:hi] for k in made[1]]
    elif hi > lo:
        keys, later = first.k(point144.key_input(points, lo, hi, first.prev)), P.later_keys(first, points, lo, hi)
    else:
        keys, later = torch.zeros(1, first.dim), [torch.zeros(1, first.dim) for _ in first.after]
    feats = P.search(points, words, pts, first.prefix, first.relative)
    query = P.query_input(first, points, words, pts)
    wh, th = torch.from_numpy(which), torch.from_numpy(there)
    asked = first.q(query)
    s = (asked @ keys.t() / math.sqrt(first.dim)).gather(1, wh) + first.age * first.rank[None, :wh.shape[1]]
    for j, kj in zip(first.after, later):
        s = s + (asked @ kj.t() / math.sqrt(first.dim)).gather(1, wh) * (torch.arange(wh.shape[1]) >= j)[None, :]
    s = s + (first.f(feats) * first.u(query)[:, None, :]).sum(-1) / math.sqrt(P.FD)
    s = s.masked_fill(~th, float("-inf"))
    return first.none(query)[:, 0], s, asked, feats, which + lo, there, lead, clen


def put(points, out, pts, logw, lead, clen):
    """Write into out the log-probability of every byte the points pts cover (as point141.with_pointer does)."""
    logw = np.asarray(logw, dtype=np.float64)
    none = points.run[pts] == 0
    out[points.at[pts[none]]] = points.ll[points.at[pts[none]]] + logw[none, 0]
    rest = np.flatnonzero(~none)
    if len(rest):
        got = point141.byte_ll(points, pts[rest], logw[rest], lead[rest], clen[rest])
        at = points.at[pts[rest]][:, None] + np.arange(MAXLEN + 1)[None, :]
        inside = points.inside[pts[rest]]
        out[at[inside]] = got[inside]


@torch.no_grad()
def batch_of(first, points, words, pts, made, tau, width):
    """The first reading of the points pts: the logarithms of its weights [B, 1 + N], lead, clen, and what the second
    reading needs of the points where the candidates get at least tau of the weight: the run of `width` candidates
    in a row that holds the most weight, and the rest."""
    none, s, asked, feats, cand, there, lead, clen = first_reading(first, points, words, pts, made)
    logw = F.log_softmax(torch.cat([none[:, None], s], 1), -1)
    act = np.flatnonzero((1.0 - logw[:, 0].exp()).numpy() >= tau)
    w = logw[act, 1:].exp()
    c = torch.cat([torch.zeros(len(act), 1), w.cumsum(1)], 1)
    idx = (c[:, width:] - c[:, :-width]).argmax(1)[:, None] + torch.arange(width)[None, :]
    kept = dict(pts=pts[act], none=none[act].numpy(), s=s[act].numpy(), asked=asked[act].numpy(),
                feats=feats[act].gather(1, idx[..., None].expand(-1, -1, feats.shape[-1])).numpy().astype(np.float16),
                words=np.take_along_axis(cand[act], idx.numpy(), 1).astype(np.int32), idx=idx.numpy().astype(np.int16),
                there=there[act], lead=lead[act].astype(np.int8), clen=clen[act].astype(np.int8))
    return logw, lead, clen, kept


def second_reading(again, text, sel):
    """The logarithms of the weights after the second reading, for the kept points sel of the text (the points, what
    was kept of the first reading, the keys of the first reading, the words): [A, 1 + N]."""
    points, cache, keys, words = text[:4]
    idx = torch.from_numpy(cache["idx"][sel].astype(np.int64))
    s = torch.from_numpy(cache["s"][sel])
    none = torch.from_numpy(cache["none"][sel])
    there = torch.from_numpy(cache["there"][sel])
    first = F.log_softmax(torch.cat([none[:, None], s], 1), -1)
    w = cache["words"][sel].astype(np.int64)
    given = torch.from_numpy(raw_states(points, w)) if again.raw else keys[torch.from_numpy(w)]
    line, line_on = None, None
    if again.attend:
        line, line_on = (torch.from_numpy(a) for a in line_states(points, words, cache["pts"][sel], again.attend))
    more, dnone = again(given, torch.from_numpy(cache["feats"][sel].astype(np.float32)),
                        torch.from_numpy(cache["asked"][sel]), first[:, 1:].gather(1, idx), there.gather(1, idx),
                        line, line_on)
    return F.log_softmax(torch.cat([(none + dnone)[:, None], s.scatter_add(1, idx, more)], 1), -1)


@torch.no_grad()
def both_readings(first, again, points, words, pts, made, tau):
    """The logarithms of the weights of the points pts after the first reading and after both [B, 1 + N], lead, clen,
    and how many of the points were read again."""
    logw, lead, clen, kept = batch_of(first, points, words, pts, made, tau, again.width)
    two = logw.clone()
    if len(kept["pts"]):
        text = (points, kept, None if again.raw else made[0], words)
        rows = torch.from_numpy(np.searchsorted(pts, kept["pts"]))
        two[rows] = second_reading(again, text, np.arange(len(kept["pts"])))
    return logw, two, lead, clen, len(kept["pts"])


@torch.no_grad()
def read_text(first, again, points, words, tau, batch=512, tell=None):
    """The log-probability of every byte of a text with the first reading alone and with both; how many points look."""
    made = P.keys_of(first, points)
    one, two, looked, t0 = points.ll.copy(), points.ll.copy(), 0, time.time()
    for n, s0 in enumerate(range(0, len(points.at), batch)):
        pts = np.arange(s0, min(s0 + batch, len(points.at)))
        logw, logw2, lead, clen, many = both_readings(first, again, points, words, pts, made, tau)
        put(points, one, pts, logw.numpy(), lead, clen)
        put(points, two, pts, logw2.numpy(), lead, clen)
        looked += many
        if tell and (n + 1) % 1000 == 0:
            tell("  %d of %d blocks (%.0f s)" % (n + 1, -(-len(points.at) // batch), time.time() - t0))
    return one, two, looked


@torch.no_grad()
def look(first, again, points, words, probes, tau):
    """At the place where each answer begins, after the first reading and after both: the weight of "none of them",
    the weight of the candidates that are the first word of the answer, whether the candidate with the most weight
    is that word (as point146.look)."""
    where = {int(a): i for i, a in enumerate(points.at)}
    made = P.keys_of(first, points)
    out = ({}, {})
    order = sorted(range(len(probes)), key=lambda i: probes[i]["at"])
    for s in range(0, len(order), 64):
        part = order[s:s + 64]
        pts = np.array([where[probes[i]["at"]] for i in part])
        assert (np.diff(pts) > 0).all()
        logw, logw2, lead, clen, _ = both_readings(first, again, points, words, pts, made, tau)
        there = points.candidates(pts)[3]
        right = there & (lead >= clen) & (clen == points.run[pts][:, None])
        for got, lw in zip(out, (logw, logw2)):
            w = np.exp(np.asarray(lw, dtype=np.float64))
            top = w[:, 1:].argmax(1)
            for b, i in enumerate(part):
                p = probes[i]
                got[(p["uuid"], p["cond"])] = (w[b, 0], (w[b, 1:] * right[b]).sum(), bool(right[b, top[b]]))
    return out


@torch.no_grad()
def collect(first, points, words, tau, width, batch=512, share=1.0, seed=0, tell=None):
    """The first reading of a text, kept: the log-probability of every byte with it (out) and, for the points where
    the candidates get at least tau of the weight, what the second reading needs."""
    made = P.keys_of(first, points)
    out = points.ll.copy()
    keep = dict(pts=[], none=[], s=[], asked=[], feats=[], words=[], idx=[], there=[], lead=[], clen=[])
    starts = np.arange(0, len(points.at), batch)
    if share < 1.0:  # a part of the blocks, picked at random (plain text)
        rng = np.random.default_rng(seed)
        starts = np.sort(rng.choice(starts, max(1, int(len(starts) * share)), replace=False))
    seen, t0 = 0, time.time()
    for n, s0 in enumerate(starts):
        pts = np.arange(s0, min(s0 + batch, len(points.at)))
        logw, lead, clen, kept = batch_of(first, points, words, pts, made, tau, width)
        put(points, out, pts, logw.numpy(), lead, clen)
        seen += len(pts)
        if len(kept["pts"]):
            for k in keep:
                keep[k].append(kept[k])
        if tell and (n + 1) % 500 == 0:
            tell("  %d of %d blocks, %d points that look (%.0f s)" % (n + 1, len(starts), sum(map(len, keep["pts"])), time.time() - t0))
    cache = {k: (np.concatenate(v) if v else np.zeros((0,))) for k, v in keep.items()}
    cache["out"], cache["seen"], cache["tau"], cache["width"] = out, np.int64(seen), np.float64(tau), np.int64(width)
    return cache


@torch.no_grad()
def read_again(again, text, batch=1024):
    """The log-probability of every byte with both readings, from what was kept of the first."""
    points, cache = text[0], text[1]
    out = cache["out"].copy()
    for s in range(0, len(cache["pts"]), batch):
        sel = np.arange(s, min(s + batch, len(cache["pts"])))
        logw = second_reading(again, text, sel)
        put(points, out, cache["pts"][sel], logw.numpy(), cache["lead"][sel].astype(np.int64), cache["clen"][sel].astype(np.int64))
    return out


def score(out, probes):
    written = [bool((out[p["at"]:p["at"] + p["length"]] > HALF).all()) for p in probes]
    bits = [-out[p["at"]:p["at"] + p["length"]].sum() / LN2 for p in probes]
    return 100.0 * float(np.mean(written)), float(np.mean(bits)), float(-out.mean() / LN2)


@torch.no_grad()
def first_choice(again, text, probes):
    """At the answers that begin with a word and where the pointer looks: is the candidate with the most weight the
    first word of the answer -- after the first reading and after both; and the share of such answers."""
    points, cache = text[0], text[1]
    row = {int(points.at[p]): i for i, p in enumerate(cache["pts"])}
    sel = np.array([row[p["at"]] for p in probes if p["at"] in row and P.IS_WORD[points.x[p["at"]]]], dtype=np.int64)
    wordy = sum(bool(P.IS_WORD[points.x[p["at"]]]) for p in probes)
    if not len(sel):
        return 0.0, 0.0, 0.0
    pts = cache["pts"][sel]
    lead, clen, there = cache["lead"][sel].astype(np.int64), cache["clen"][sel].astype(np.int64), cache["there"][sel]
    right = there & (lead >= clen) & (clen == points.run[pts][:, None])
    one = F.log_softmax(torch.cat([torch.from_numpy(cache["none"][sel])[:, None], torch.from_numpy(cache["s"][sel])], 1), -1)
    two = second_reading(again, text, sel)
    hit = lambda logw: float(right[np.arange(len(sel)), logw[:, 1:].argmax(1).numpy()].sum())
    return 100.0 * hit(one) / wordy, 100.0 * hit(two) / wordy, 100.0 * len(sel) / wordy


def load(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def again_of(path):
    k = torch.load(path, weights_only=True, map_location="cpu")
    again = Again(**k["shape"])
    again.load_state_dict(k["model"])
    again.eval()
    for p in again.parameters():
        p.requires_grad_(False)
    return again, k


def read(args):
    from cache114 import lm
    first, _ = P.head_of(args.first)
    again, k = again_of(args.again)
    points = states144.load(args.states)
    words = P.Words(points, P.counts_of(args.counts))
    t0 = time.time()
    one, two, looked = read_text(first, again, points, words, k["tau"], tell=lm.log)
    name = os.path.basename(args.states.rstrip("/"))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.save(args.out, two.astype(np.float32))
    lm.log("POINT148 %s reads %s: the cell %.4f bits a byte, with the first reading %.4f, with both %.4f (%+.2f %% to "
           "the first); %d of %d points are read again (%.1f %%); the readings took %.0f s" % (
               os.path.basename(args.again), name, points.bits, -one.mean() / LN2, -two.mean() / LN2,
               100 * (two.mean() / one.mean() - 1), looked, len(points.at), 100.0 * looked / max(len(points.at), 1),
               time.time() - t0))


def teach(args):
    from cache114 import lm
    assert len(args.school) == len(args.school_cache), "a kept first reading for every school"
    assert len(args.dev) == len(args.dev_cache) == len(args.probes), "a kept first reading and answers for every dev part"
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    first, _ = P.head_of(args.first)
    counts = P.counts_of(args.counts)

    def text_of(folder, path):
        points = states144.load(folder)
        return points, load(path), None if args.raw else P.keys_of(first, points)[0], P.Words(points, counts)

    texts = [text_of(f, c) for f, c in zip(args.school, args.school_cache)] + [text_of(args.plain, args.plain_cache)]
    devs = [text_of(f, c) + (P.dev_probes(p),) for f, c, p in zip(args.dev, args.dev_cache, args.probes)]
    tau, width = float(texts[0][1]["tau"]), int(texts[0][1]["width"])
    for t in texts + devs:
        assert float(t[1]["tau"]) == tau and int(t[1]["width"]) == width, "the first readings were kept differently"
    again = Again(first.dim, texts[0][1]["feats"].shape[-1], first.hidden, width, args.hidden, args.kd, args.qd,
                  args.fd, args.layers, args.raw, args.attend)

    def dev_line(scores):
        return "; ".join("%s: written %.1f %% of %d, an answer costs %.2f bits, all bytes %.4f, the first choice is right "
                         "at %.1f %%" % (os.path.basename(f.rstrip("/")), w, len(d[4]), b, a, c)
                         for f, d, (w, b, a, c) in zip(args.dev, devs, scores))

    before = [score(d[1]["out"], d[4]) + (first_choice(again, d, d[4])[0],) for d in devs]
    lm.log("POINT148 teach: a second reader of %d weights (a run of %d words, both ways, %d units, %d layers%s%s) on "
           "top of %s; the points that look: the schools %s, plain text %d of %d; the dev parts after the first "
           "reading: %s" % (
               sum(p.numel() for p in again.parameters()), width, args.hidden, args.layers,
               ", the states of the cell" if args.raw else ", the keys of the first reading",
               ", looks at %d words of the line" % args.attend if args.attend else "", os.path.basename(args.first),
               " + ".join("%d of %d" % (len(t[1]["pts"]), int(t[1]["seen"])) for t in texts[:-1]),
               len(texts[-1][1]["pts"]), int(texts[-1][1]["seen"]), dev_line(before)))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    opt = torch.optim.Adam(again.parameters(), lr=args.lr)
    order = [(t, s) for t, text in enumerate(texts) for s in range(0, len(text[1]["pts"]) - args.batch + 1, args.batch)]
    if args.blocks:
        order = [order[i] for i in sorted(rng.choice(len(order), min(args.blocks, len(order)), replace=False))]
    total, done, best, best_epoch = args.epochs * len(order), 0, None, 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        again.train()
        perms = [rng.permutation(len(text[1]["pts"])) for text in texts]
        got, seen = [0.0] * len(texts), [0] * len(texts)
        for i in rng.permutation(len(order)):
            t, s = order[i]
            points, cache = texts[t][0], texts[t][1]
            sel = np.sort(perms[t][s:s + args.batch])
            for group in opt.param_groups:
                group["lr"] = args.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * done / total)))
            logw = second_reading(again, texts[t], sel)
            pts, lead, clen = cache["pts"][sel], cache["lead"][sel].astype(np.int64), cache["clen"][sel].astype(np.int64)
            gain = point141.gain_of(points, pts, logw, lead, clen)
            with torch.no_grad():
                one = F.log_softmax(torch.cat([torch.from_numpy(cache["none"][sel])[:, None], torch.from_numpy(cache["s"][sel])], 1), -1)
                was = point141.gain_of(points, pts, one, lead, clen)
            opt.zero_grad()
            (-gain.mean()).backward()
            nn.utils.clip_grad_norm_(again.parameters(), 1.0)
            opt.step()
            done += 1
            got[t] += (gain.detach() - was).sum().item()
            seen[t] += len(sel)
        again.eval()
        scores = [score(read_again(again, d), d[4]) + (first_choice(again, d, d[4])[1],) for d in devs]
        lm.log("epoch %d taught (%.0f s): the second reading takes %s bits off a point of the schools that looks, %.4f "
               "off one of plain text" % (epoch, time.time() - t0, " and ".join(
                   "%.4f" % (got[t] / LN2 / max(seen[t], 1)) for t in range(len(texts) - 1)),
                   got[-1] / LN2 / max(seen[-1], 1)))
        mark = (float(np.mean([s[0] for s in scores])), -float(np.mean([s[1] for s in scores])))
        lm.log("epoch %d  dev: %s; on average written %.1f %%, an answer costs %.2f bits" % (
            epoch, dev_line(scores), mark[0], -mark[1]))
        if best is None or mark > best:
            best, best_epoch = mark, epoch
            torch.save(dict(model=again.state_dict(), shape=again.shape, epoch=epoch, dev=[list(s) for s in scores],
                            first=os.path.basename(args.first), tau=tau), args.out + ".new")
            os.replace(args.out + ".new", args.out)
    lm.log("POINT148 teach done: kept epoch %d of %d (written %.1f %% of the dev answers on average, an answer costs "
           "%.2f bits): %s" % (best_epoch, args.epochs, best[0], -best[1], args.out))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--first", required=True, help="the pointer of stage 146 that reads first")
    c.add_argument("--counts", required=True, help="the word counts of the taught part of enwik8 (stage 146)")
    c.add_argument("--states", required=True, help="the kept states of a text")
    c.add_argument("--out", required=True)
    c.add_argument("--tau", type=float, default=0.2, help="the weight the candidates must get for a second reading")
    c.add_argument("--width", type=int, default=48, help="the words of the run that is read again")
    c.add_argument("--share", type=float, default=1.0, help="plain text: only this share of the blocks")
    t = sub.add_parser("teach")
    t.add_argument("--first", required=True)
    t.add_argument("--counts", required=True)
    t.add_argument("--school", nargs="+", required=True, help="the kept states of the taught parts of the schools")
    t.add_argument("--school-cache", nargs="+", required=True, help="their first readings (collect)")
    t.add_argument("--plain", required=True, help="the kept states of a piece of plain text")
    t.add_argument("--plain-cache", required=True)
    t.add_argument("--dev", nargs="+", required=True, help="the kept states of the dev parts")
    t.add_argument("--dev-cache", nargs="+", required=True)
    t.add_argument("--probes", nargs="+", required=True, help="where the answers of each dev part stand")
    t.add_argument("--out", required=True)
    t.add_argument("--raw", action="store_true", help="the words are given by the states of the cell, not by keys")
    t.add_argument("--attend", type=int, default=0, help="compare every word with so many words of the line")
    t.add_argument("--hidden", type=int, default=64)
    t.add_argument("--kd", type=int, default=48)
    t.add_argument("--qd", type=int, default=32)
    t.add_argument("--fd", type=int, default=16)
    t.add_argument("--layers", type=int, default=1)
    t.add_argument("--epochs", type=int, default=6)
    t.add_argument("--batch", type=int, default=256)
    t.add_argument("--blocks", type=int, default=0, help="a trial: only so many blocks, picked at random")
    t.add_argument("--lr", type=float, default=2e-3)
    t.add_argument("--seed", type=int, default=0)
    r = sub.add_parser("read")
    r.add_argument("--first", required=True)
    r.add_argument("--again", required=True)
    r.add_argument("--counts", required=True)
    r.add_argument("--states", required=True)
    r.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    if args.what == "teach":
        return teach(args)
    if args.what == "read":
        return read(args)
    from cache114 import lm
    first, _ = P.head_of(args.first)
    points = states144.load(args.states)
    words = P.Words(points, P.counts_of(args.counts))
    cache = collect(first, points, words, args.tau, args.width, share=args.share, tell=lm.log)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(args.out, **cache)
    lm.log("POINT148 collect %s with %s: %d points read, %d of them look (the candidates get %.2f of the weight or "
           "more); all bytes with the first reading %.4f bits (the cell %.4f): %s" % (
               os.path.basename(args.states.rstrip("/")), os.path.basename(args.first), int(cache["seen"]),
               len(cache["pts"]), args.tau, -cache["out"].mean() / LN2, points.bits, args.out))


if __name__ == "__main__":
    main()
