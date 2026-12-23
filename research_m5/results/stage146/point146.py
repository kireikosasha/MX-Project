"""Stage 146: the pointer searches the page.  The pointer of stages 141-145 compares one state of the cell at the
point with the states around every candidate.  Here every candidate also gets what a search of the page gives, with
no weights in the search itself (--search): which words of the line of the point (the question, when the point is an
answer) stand near the candidate, counted by how rare the words are; whether the candidate itself stands in the line;
whether the words before the candidate are the words before the point.  The pointer learns how to use these numbers.
It may also ask with the states of the cell after the first words of the line (--start N): how the question began;
and see a candidate also by the state of the cell after the word that stands J words after it (--after J ...), where
that word stands before the point.  Tried in the trial before the stage was named and kept for it: the search may
match words by their first five bytes too (--prefix) and tell a candidate how it stands against the best one
(--relative).  The mixture, the candidates and the aim of the teaching are those of stage 141 (point141.py), the keys
those of stage 144 (point144.py); the cell is frozen and is not run: its states are kept by states144.py.

    python point146.py counts --enwik8 PATH/enwik8 --out data/word-counts.npz
    python point146.py teach --counts C --school S [S ...] --dev D [D ...] --probes P [P ...] --plain T --head OUT.pt
                             [--like HEAD.pt | --prev N --mid M --dim D] [--search] [--start N] [--after J ...]
                             [--prefix] [--relative]
    python point146.py read --counts C --states S --head H --out FILE.npy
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
sys.path.insert(0, os.path.join(HERE, "..", "stage144"))
sys.path.insert(0, os.path.join(HERE, "..", "stage141"))
import point141  # noqa: E402
import point144  # noqa: E402
import states144  # noqa: E402
from point141 import CANDS, IS_WORD, MAXLEN  # noqa: E402
from point144 import HALF, LN2  # noqa: E402

WINS = (2, 6, 16)  # the words looked at on each side of a candidate
LINE = 32  # the words of the line of a point that are searched for, at most
NF = 2 * len(WINS) + 5
PRE = 5  # the first bytes of a word that make its beginning


FD = 16


def nf_of(prefix, relative):
    return NF + (2 * len(WINS) + 1 if prefix else 0) + (2 if relative else 0)


GO = CANDS + max(WINS) + 2
LOWER = np.arange(256, dtype=np.uint8)
LOWER[ord("A"):ord("Z") + 1] += 32
POW = np.array([pow(1099511628211, i, 1 << 64) for i in range(MAXLEN)], dtype=np.uint64)


def word_ids(x, at, run, chunk=1 << 18):
    """A number for every word: of its bytes in lower case."""
    low = LOWER[np.asarray(x)]
    out = np.empty(len(at), dtype=np.uint64)
    j = np.arange(MAXLEN)[None, :]
    for s in range(0, len(at), chunk):
        a, r = at[s:s + chunk], run[s:s + chunk]
        b = np.where(j < r[:, None], low[np.minimum(a[:, None] + j, len(low) - 1)].astype(np.uint64) + np.uint64(1),
                     np.uint64(0))
        out[s:s + chunk] = (b * POW[None, :]).sum(1, dtype=np.uint64)
    return out.view(np.int64)


def count_words(path, size, out):
    """How many times every word stands in the first `size` bytes of a text (the taught part of enwik8)."""
    with open(path, "rb") as fh:
        x = np.frombuffer(fh.read(size), dtype=np.uint8)
    w = IS_WORD[x]
    at = np.flatnonzero(w & ~np.concatenate([[False], w[:-1]]))
    stops = np.concatenate([np.flatnonzero(~w), [len(x)]])
    run = stops[np.searchsorted(stops, at)] - at
    keep = run <= MAXLEN
    uniq, cnt = np.unique(word_ids(x, at[keep], run[keep]), return_counts=True)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    np.savez(out, uniq=uniq, cnt=cnt.astype(np.int64), total=np.int64(keep.sum()))
    return len(uniq), int(keep.sum())


def counts_of(path):
    k = np.load(path)
    return k["uniq"], k["cnt"], int(k["total"])


class Words:
    """What the search of a page needs of a kept text: a number for every word, how rare it is (by the counts of
    the taught part of enwik8: 0 for the commonest words, 1 for a word never seen), and for every point the first
    word of its line -- not before the page and at most LINE words back."""

    def __init__(self, points, counts):
        w = points.words
        self.id = word_ids(points.x, points.at[w], points.run[w])
        self.pid = word_ids(points.x, points.at[w], np.minimum(points.run[w], PRE))
        uniq, cnt, total = counts
        pos = np.minimum(np.searchsorted(uniq, self.id), len(uniq) - 1)
        seen = np.where(uniq[pos] == self.id, cnt[pos], 0)
        top = math.log(cnt.max() + 1.0)
        self.rare = (1.0 - np.log(seen + 1.0) / top).astype(np.float32)
        nl = np.flatnonzero(np.asarray(points.x) == 10)
        k = np.searchsorted(nl, points.at)  # the newlines before the point
        start = np.where(k > 0, nl[np.maximum(k - 1, 0)] + 1, 0)
        line = np.searchsorted(points.at[w], start)
        self.line = np.minimum(np.maximum(np.maximum(line, points.page_first), points.before - LINE), points.before)


def search(points, words, pts, prefix=False, relative=False):
    """What the search of the page gives for every candidate of the points pts: [B, CANDS, nf].  Candidate n of a
    point is the word n + 1 words back, as in Points.candidates."""
    nw, first, line = points.before[pts], points.page_first[pts], words.line[pts]
    idx = nw[:, None] - 1 - np.arange(GO)[None, :]
    ok = idx >= first[:, None]
    idc = np.clip(idx, 0, max(len(words.id) - 1, 0))
    rare = np.where(ok, words.rare[idc], 0.0)
    inl = ok & (idx >= line[:, None])  # the word stands in the line of the point
    n = np.arange(CANDS)

    def windows(ids):
        match = ((ids[:, :, None] == ids[:, None, :LINE]) & inl[:, None, :LINE]).any(-1) & ok & ~inl
        a = np.where(match, rare, 0.0)
        c = np.concatenate([np.zeros((len(pts), 1), np.float32), np.cumsum(a, 1)], 1)  # c[:, k]: the sum of a[:, :k]
        raw = []
        for w in WINS:
            raw.append(c[:, n + 1 + w] - c[:, n + 1])  # the w words before the candidate in the text
            raw.append(c[:, n] - c[:, np.maximum(n - w, 0)])  # the w words after it, up to the point
        return raw, match

    ids = words.id[idc]
    raw, match = windows(ids)
    feats = [np.log1p(r) for r in raw]
    prev1 = ok[:, 1:CANDS + 1] & ok[:, :1] & (ids[:, 1:CANDS + 1] == ids[:, :1])
    prev2 = prev1 & ok[:, 2:CANDS + 2] & ok[:, 1:2] & (ids[:, 2:CANDS + 2] == ids[:, 1:2])
    feats += [match[:, :CANDS], inl[:, :CANDS], rare[:, :CANDS], prev1, prev2]
    if prefix:
        praw, pmatch = windows(words.pid[idc])
        feats += [np.log1p(r) for r in praw] + [pmatch[:, :CANDS]]
        raw = praw
    if relative:
        for k in (1, 2):  # the windows of 6 and of 16 words: both sides against the best candidate of the point
            both = np.where(ok[:, :CANDS] & ~inl[:, :CANDS], raw[2 * k] + raw[2 * k + 1], 0.0)
            feats.append(both / (both.max(1, keepdims=True) + 1e-6))
    return torch.from_numpy(np.stack(feats, -1).astype(np.float32))


def start_states(points, words, pts, starts=2):
    """The states of the cell after the first words of the line of each point (zeros where the line has no such
    word yet): [B, starts * H]."""
    nw, line = points.before[pts], words.line[pts]
    out = []
    for k in range(starts):
        w = line + k
        got = points.table[points.end_row[np.clip(w, 0, max(len(points.words) - 1, 0))]].astype(np.float32)
        out.append(got * (w < nw)[:, None])
    return np.concatenate(out, 1)


class Head(nn.Module):
    def __init__(self, hidden, mid=128, dim=64, prev=0, search=False, start=0, prefix=False, relative=False, after=()):
        super().__init__()
        self.hidden, self.mid, self.dim, self.prev, self.search, self.start = hidden, mid, dim, prev, search, int(start)
        self.prefix, self.relative, self.after = prefix, relative, tuple(int(j) for j in after)
        # a candidate is also what stands after it: the state of the cell after the word j words on
        self.ka = nn.ModuleList([nn.Sequential(nn.Linear(hidden, mid), nn.Tanh(), nn.Linear(mid, dim))
                                 for _ in self.after])
        qin = (1 + prev + self.start) * hidden
        self.q = nn.Sequential(nn.Linear(qin, mid), nn.Tanh(), nn.Linear(mid, dim))
        self.k = nn.Sequential(nn.Linear((2 + prev) * hidden, mid), nn.Tanh(), nn.Linear(mid, dim))
        self.none = nn.Linear(qin, 1)
        self.age = nn.Parameter(torch.zeros(1))
        nn.init.constant_(self.none.bias, 8.0)  # at first nearly all the weight is on "none of them"
        self.register_buffer("rank", torch.log(torch.arange(1, CANDS + 1, dtype=torch.float32)))
        if search:
            self.f = nn.Sequential(nn.Linear(nf_of(prefix, relative), 32), nn.Tanh(), nn.Linear(32, FD))
            self.u = nn.Linear(qin, FD)

    def weigh(self, query, keys, which, there, feats=None, later=()):
        """The logarithms of the weights, [B, 1 + N]; column 0 is "none of them"."""
        asked = self.q(query)
        scores = asked @ keys.t() / math.sqrt(self.dim)
        s = scores.gather(1, which) + self.age * self.rank[None, :which.shape[1]]
        for j, kj in zip(self.after, later):  # only where the word j words on stands before the point
            more = (asked @ kj.t() / math.sqrt(self.dim)).gather(1, which)
            s = s + more * (torch.arange(which.shape[1]) >= j)[None, :]
        if self.search:
            s = s + (self.f(feats) * self.u(query)[:, None, :]).sum(-1) / math.sqrt(FD)
        s = s.masked_fill(~there, float("-inf"))
        return F.log_softmax(torch.cat([self.none(query), s], -1), -1)


def query_input(head, points, words, pts):
    q = point144.query_input(points, pts, head.prev)
    return torch.cat([q, torch.from_numpy(start_states(points, words, pts, head.start))], 1) if head.start else q


def later_keys(head, points, lo, hi):
    """For the words lo..hi-1 and every j of head.after: the key made of the state after the word j words on."""
    out = []
    for j, net in zip(head.after, head.ka):
        rows = points.end_row[np.minimum(np.arange(lo, hi) + j, len(points.words) - 1)]
        out.append(net(torch.from_numpy(points.table[rows].astype(np.float32))))
    return out


def keys_of(head, points, chunk=16384):
    if not len(points.words):
        return None
    with torch.no_grad():
        spans = [(s, min(s + chunk, len(points.words))) for s in range(0, len(points.words), chunk)]
        keys = torch.cat([head.k(point144.key_input(points, a, b, head.prev)) for a, b in spans])
        parts = [later_keys(head, points, a, b) for a, b in spans]
        return keys, [torch.cat([p[i] for p in parts]) for i in range(len(head.after))]


def weights_of(head, points, words, pts, made=None):
    lo, hi, which, there, lead, clen = points.candidates(pts)
    if hi > lo and made is not None:
        keys, later = made[0][lo:hi], [k[lo:hi] for k in made[1]]
    elif hi > lo:
        keys, later = head.k(point144.key_input(points, lo, hi, head.prev)), later_keys(head, points, lo, hi)
    else:
        keys, later = torch.zeros(1, head.dim), [torch.zeros(1, head.dim) for _ in head.after]
    feats = search(points, words, pts, head.prefix, head.relative) if head.search else None
    logw = head.weigh(query_input(head, points, words, pts), keys, torch.from_numpy(which), torch.from_numpy(there),
                      feats, later)
    return logw, which + lo, there, lead, clen


def with_head(points, words, head, batch=512):
    """The log-probability of every byte of a text with the pointer."""
    made = keys_of(head, points)
    with torch.no_grad():
        out, _ = point141.with_pointer(points, lambda pts: weights_of(head, points, words, pts, made), batch)
    return out


def head_of(path):
    k = torch.load(path, weights_only=True, map_location="cpu")
    start = 2 if k["start"] is True else int(k["start"])  # the first round of the trial kept "True" for two words
    head = Head(k["hidden"], k["mid"], k["dim"], k["prev"], k["search"], start, k.get("prefix", False),
                k.get("relative", False), k.get("after", ()))
    head.load_state_dict(k["model"])
    head.eval()
    return head, k


def look(head, points, words, probes):
    """At the place where each answer begins: the weight of "none of them", the weight of the candidates that are
    the first word of the answer, whether the candidate with the most weight is that word."""
    where = {int(a): i for i, a in enumerate(points.at)}
    out = {}
    order = sorted(range(len(probes)), key=lambda i: probes[i]["at"])
    with torch.no_grad():
        for s in range(0, len(order), 64):
            part = order[s:s + 64]
            pts = np.array([where[probes[i]["at"]] for i in part])
            logw, _, there, lead, clen = weights_of(head, points, words, pts)
            w = np.exp(np.asarray(logw, dtype=np.float64))
            right = there & (lead >= clen) & (clen == points.run[pts][:, None])
            top = w[:, 1:].argmax(1)
            for b, i in enumerate(part):
                p = probes[i]
                out[(p["uuid"], p["cond"])] = (w[b, 0], (w[b, 1:] * right[b]).sum(), bool(right[b, top[b]]))
    return out


def dev_probes(path):
    """The answers an epoch is chosen by: the dev part of a school whose page holds the answer."""
    with open(path) as fh:
        return [p for p in map(json.loads, fh)
                if p["split"] == "valid" and p.get("part", "dev") == "dev" and p["in_passage"]]


def dev_score(points, words, head, probes, batch=512):
    out = with_head(points, words, head, batch)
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
    sees = ""
    if args.search:
        sees += ", the search of the page%s%s" % (" with beginnings of words" if args.prefix else "",
                                                 " and relative strength" if args.relative else "")
    if args.start:
        sees += ", %d words of the start of the line" % args.start
    if args.after:
        sees += ", the states %s words after a candidate" % list(args.after)
    lm.log("POINT146 teach: a pointer of %d weights (mid %d, dim %d, %d words before%s); the schools %s points, the "
           "dev parts %s answers, plain text %d points" % (
               sum(p.numel() for p in head.parameters()), args.mid, args.dim, args.prev, sees,
               " + ".join(str(len(s.at)) for s, _ in schools), " + ".join(str(len(p)) for _, _, p in devs),
               len(plain[0].at)))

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
    if args.blocks:
        school_blocks = [school_blocks[i] for i in sorted(rng.choice(len(school_blocks), args.blocks, replace=False))]
    plain_blocks = np.arange(0, len(plain[0].at) - args.batch + 1, args.batch)
    n_plain = min(int(len(school_blocks) * args.plain_share), len(plain_blocks))
    total, done = args.epochs * (len(school_blocks) + n_plain), 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        head.train()
        order = school_blocks + [(len(schools), s) for s in rng.choice(plain_blocks, n_plain, replace=False)]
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
        lm.log("epoch %d taught: %d blocks of the schools (the pointer takes %s bits a point off), %d of plain text "
               "(%.4f) (%.0f s)" % (
                   epoch, len(school_blocks), " and ".join("%.4f" % (got[i] / LN2 / max(seen[i], 1)) for i in range(len(schools))),
                   n_plain, got[-1] / LN2 / max(seen[-1], 1), time.time() - t0))
        lm.log("epoch %d  dev: %s; on average written %.1f %%, an answer costs %.2f bits" % (
            epoch, "; ".join("%s: written %.1f %% of %d, an answer costs %.2f bits, all bytes %.4f bits" % (
                os.path.basename(f.rstrip("/")), d["written"], d["answers"], d["bits"], d["all"])
                for f, d in zip(args.dev, ds)),
            np.mean([d["written"] for d in ds]), np.mean([d["bits"] for d in ds])))
        mark = (np.mean([d["written"] for d in ds]), -np.mean([d["bits"] for d in ds]))
        if best is None or mark > best:
            best, best_epoch = mark, epoch
            keep(epoch, ds)
    lm.log("POINT146 teach done: kept epoch %d of %d (written %.1f %% of the dev answers on average, an answer costs "
           "%.2f bits): %s" % (best_epoch, args.epochs, best[0], -best[1], args.head))


def read(args):
    from cache114 import lm
    points = states144.load(args.states)
    words = Words(points, counts_of(args.counts))
    head, _ = head_of(args.head)
    t0 = time.time()
    out = with_head(points, words, head, args.batch)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.save(args.out, out.astype(np.float32))
    lm.log("POINT146 %s reads %s: the cell %.4f bits a byte, with the pointer %.4f (%+.2f %%); %d points, %d of them "
           "words; the pointer took %.0f s" % (
               os.path.basename(args.head), os.path.basename(args.states.rstrip("/")), points.bits, -out.mean() / LN2,
               100 * (out.mean() / points.ll.mean() - 1), len(points.at), len(points.words), time.time() - t0))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    c = sub.add_parser("counts")
    c.add_argument("--enwik8", required=True)
    c.add_argument("--size", type=int, default=90 * 10 ** 6, help="the bytes counted: the taught part of enwik8")
    c.add_argument("--out", required=True)
    t = sub.add_parser("teach")
    t.add_argument("--counts", required=True, help="the word counts of the taught part of enwik8")
    t.add_argument("--school", nargs="+", required=True, help="the kept states of the taught parts of the schools")
    t.add_argument("--dev", nargs="+", required=True, help="the kept states of the dev parts")
    t.add_argument("--probes", nargs="+", required=True, help="where the answers of each dev part stand")
    t.add_argument("--plain", required=True, help="the kept states of a piece of plain text")
    t.add_argument("--plain-share", type=float, default=0.5, help="blocks of plain text for a block of the schools")
    t.add_argument("--blocks", type=int, default=0, help="a trial: only so many blocks of the schools, picked at random")
    t.add_argument("--like", help="a pointer of stage 144: its form (mid, dim, words before) is taken")
    t.add_argument("--mid", type=int, default=128)
    t.add_argument("--dim", type=int, default=64)
    t.add_argument("--prev", type=int, default=0, help="how many words before are seen (stage 144)")
    t.add_argument("--search", action="store_true", help="every candidate gets what the search of the page gives")
    t.add_argument("--start", type=int, default=0,
                   help="the pointer asks with the states after so many first words of the line too")
    t.add_argument("--prefix", action="store_true", help="the search also matches words by their first bytes")
    t.add_argument("--relative", action="store_true",
                   help="the search also tells a candidate how it stands against the best one")
    t.add_argument("--after", type=int, nargs="*", default=[],
                   help="a candidate is also the state of the cell after the word so many words on")
    t.add_argument("--epochs", type=int, default=6)
    t.add_argument("--batch", type=int, default=512)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--head", required=True)
    r = sub.add_parser("read")
    r.add_argument("--counts", required=True)
    r.add_argument("--states", required=True)
    r.add_argument("--head", required=True)
    r.add_argument("--batch", type=int, default=512)
    r.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.what == "counts":
        n, total = count_words(args.enwik8, args.size, args.out)
        print("POINT146 counts: %d different words, %d words in all: %s" % (n, total, args.out))
    elif args.what == "teach":
        teach(args)
    else:
        read(args)


if __name__ == "__main__":
    main()
