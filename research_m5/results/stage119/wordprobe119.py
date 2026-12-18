"""Stage 119, a probe before any training: would the reader, asked for the whole next word, tell the first byte of a
word better than it does byte by byte?

The bits of the cell are in the first byte of a word (stage 115: 41 % of them, 3.4 bits each), and neither the
memories, nor the second level, nor a search by meaning move them much (stages 115-117).  The first byte of a word is
the choice of the word.  Old word-and-character models (and the prediction of several tokens at once of Gloeckle et
al., 2024, which helped byte models most) read by bytes but are taught to name whole words.  The probe:

  * the vocabulary: the V most frequent words of the training text (runs of letters, digits and bytes >= 0x80, as in
    slow116.py), sorted as bytes, so the words with a given beginning are one run of it;
  * at every place whose previous byte is not in a word (a "start"), the kept cell's LSTM output h (256 numbers) goes
    into a head, a linear map to V + 2 classes: the V words, another word (OOV), no word (the next byte is not in a
    word).  The head is taught on the starts of the last training piece (80..88 MB, its memories counted without its
    own documents, as in training), Adam, two passes; the cell stays as it is;
  * from the head at the start s of a word w of length L, the share of the true byte at s + j:
      j = 0:      P(words beginning with w[0]) + P(OOV) * u(w[0])
      0 < j < L:  P(words beginning with w[:j+1]) / P(words beginning with w[:j])
      j = L:      P(the word w[:L] itself) / P(words beginning with w[:L]) * q_end(the byte after the word)
    and at a start with no word, P(no word) * q0(the byte); u, q_end and q0 are the counted shares of first bytes of
    other words, of bytes after a word and of bytes at a start without a word (the training piece).  Where no word of
    the vocabulary begins with what is read of the word, the head is silent;
  * mixing, as in knn117.py: p = (1 - lambda) p_cell + lambda p_word, lambda for each bucket (place: start without a
    word, 0, 1, 2, 3+, end of the word; tercile of the head's largest probability at the start) chosen on the first
    half of valid from a grid, judged on the second half; the control is the same with the heads of the starts
    shuffled between starts.  The rule is in README (stage 119).

    python wordprobe119.py --enwik8 PATH/enwik8 --keep A.keep B.keep
"""
import argparse
import array
import bisect
import collections
import math
import os
import re
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage117"))
import knn117 as knn  # noqa: E402
from knn117 import WORD, cache, dyneval115, second114  # noqa: E402

WORD_RE = re.compile(rb"[0-9A-Za-z\x80-\xff]+")
GRID = knn.GRID


def vocabulary(text, size):
    counts = collections.Counter(WORD_RE.findall(text))
    return sorted(w for w, _ in counts.most_common(size))


class Places:
    """For a text: the starts (previous byte not in a word), the class of each start, and for every place spoken for
    the start it hangs on, its place in the word and the ranges of the vocabulary it needs."""

    def __init__(self, x, voc, first_prev_in_word=False):
        n = len(x)
        isw = WORD[x]
        prev_isw = np.concatenate([[first_prev_in_word], isw[:-1]])
        self.starts = np.flatnonzero(~prev_isw)
        V = len(voc)
        self.oov, self.none = V, V + 1
        index = {w: i for i, w in enumerate(voc)}
        cls = np.full(len(self.starts), self.none, np.int64)
        src, place, plo, phi, xlo, xhi, exact, pos = (array.array("q") for _ in range(8))
        memo = {}
        raw = x.tobytes()
        for r, s in enumerate(self.starts):
            if not isw[s]:
                continue
            e = s
            while e < n and isw[e]:
                e += 1
            w = raw[s:e]
            cls[r] = index.get(w, self.oov)
            if w not in memo:
                rows = []
                for j in range(len(w) + 1):
                    p = w[:j]
                    lo, hi = bisect.bisect_left(voc, p), bisect.bisect_left(voc, p + b"\xff")
                    if j < len(w):
                        q = w[:j + 1]
                        a, b = bisect.bisect_left(voc, q), bisect.bisect_left(voc, q + b"\xff")
                        ex = -1
                    else:
                        a = b = 0
                        ex = lo if lo < V and voc[lo] == w else -1
                    rows.append((lo, hi, a, b, ex))
                memo[w] = rows
            for j, (lo, hi, a, b, ex) in enumerate(memo[w]):
                if s + j >= n:
                    break
                src.append(r)
                place.append(j if j < len(w) else -1)
                plo.append(lo); phi.append(hi); xlo.append(a); xhi.append(b); exact.append(ex); pos.append(s + j)
        self.cls = cls
        a = lambda v: np.frombuffer(v, np.int64).copy()
        self.src, self.place, self.plo, self.phi = a(src), a(place), a(plo), a(phi)
        self.xlo, self.xhi, self.exact, self.pos = a(xlo), a(xhi), a(exact), a(pos)
        self.nonword_starts = np.flatnonzero(cls == self.none)


def counted(x, places):
    """u (first bytes of OOV words), q_end (bytes after a word), q0 (bytes at a start without a word)."""
    u = np.ones(256)
    q_end = np.ones(256)
    q0 = np.ones(256)
    st = places.starts
    oov = st[places.cls == places.oov]
    np.add.at(u, x[oov], 1)
    ends = places.pos[places.place < 0]
    np.add.at(q_end, x[ends[ends < len(x)]], 1)
    nw = st[places.cls == places.none]
    np.add.at(q0, x[nw], 1)
    return u / u.sum(), q_end / q_end.sum(), q0 / q0.sum()


def teach(h, cls, classes, threads, passes=2, batch=2048, rate=2e-3, seed=0):
    torch.manual_seed(seed)
    head = torch.nn.Linear(h.shape[1], classes)
    opt = torch.optim.Adam(head.parameters(), lr=rate)
    ht, ct = torch.from_numpy(h), torch.from_numpy(cls)
    n = len(ht)
    steps = passes * (n // batch)
    done = 0
    for p in range(passes):
        order = torch.randperm(n)
        run = None
        for i in range(0, n - batch + 1, batch):
            b = order[i:i + batch]
            for g in opt.param_groups:
                g["lr"] = rate * 0.5 * (1 + math.cos(math.pi * done / steps))
            loss = F.cross_entropy(head(ht[b].float()), ct[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            done += 1
            run = loss.item() if run is None else 0.99 * run + 0.01 * loss.item()
        knn.log("    head pass %d: loss %.3f nats" % (p + 1, run))
    return head


@torch.no_grad()
def shares(head, h, places, x, u, q_end, q0, chunk=4096):
    """The share of the true byte at every place spoken for, and the head's largest probability at each start."""
    V = places.oov
    m = len(places.starts)
    top = np.zeros(m)
    share = np.zeros(len(places.src))
    order = np.argsort(places.src, kind="stable")
    src_sorted = places.src[order]
    bounds = np.searchsorted(src_sorted, np.arange(0, m + chunk, chunk))
    for c, r0 in enumerate(range(0, m, chunk)):
        r1 = min(r0 + chunk, m)
        p = F.softmax(head(torch.from_numpy(h[r0:r1])), -1).double()
        top[r0:r1] = p.max(-1).values.numpy()
        C = torch.zeros(r1 - r0, V + 1, dtype=torch.float64)
        C[:, 1:] = torch.cumsum(p[:, :V], -1)
        sel = order[bounds[c]:bounds[c + 1]]
        if len(sel) == 0:
            continue
        rr = torch.from_numpy(places.src[sel] - r0)
        mass = lambda lo, hi: (C[rr, torch.from_numpy(hi)] - C[rr, torch.from_numpy(lo)]).numpy()
        pre = mass(places.plo[sel], places.phi[sel])
        nxt = mass(places.xlo[sel], places.xhi[sel])
        ex = places.exact[sel]
        exm = np.where(ex >= 0, mass(np.maximum(ex, 0), np.maximum(ex, 0) + 1), 0.0)
        pl = places.place[sel]
        xb = x[np.minimum(places.pos[sel], len(x) - 1)]
        poov = p[rr, V].numpy()
        s = np.where(pl == 0, nxt + poov * u[xb], 0.0)
        mid = pl > 0
        s = np.where(mid, nxt / np.maximum(pre, 1e-300), s)
        end = pl < 0
        s = np.where(end, exm / np.maximum(pre, 1e-300) * q_end[xb], s)
        s = np.where((pl != 0) & (places.phi[sel] <= places.plo[sel]), -1.0, s)  # silent
        share[sel] = s
    return share, top


def probe(name, p_cell, places, share, top, none_share, x, tag):
    n = len(x)
    half = n // 2
    cuts = np.quantile(top, [1 / 3, 2 / 3])
    tb = np.digitize(top, cuts)
    p_word = np.full(n, 1 / 256)
    bucket = np.zeros(n, np.int64)
    ok = share >= 0
    pos = places.pos[ok]
    keep = pos < n
    pos = pos[keep]
    pl = places.place[ok][keep]
    p_word[pos] = share[ok][keep]
    kind = np.where(pl < 0, 5, np.minimum(pl, 3) + 1)
    bucket[pos] = 1 + kind * 3 + tb[places.src[ok][keep]]
    ns = places.starts[places.nonword_starts]
    p_word[ns] = none_share
    bucket[ns] = 1 + 0 * 3 + tb[places.nonword_starts]
    before = -np.log2(p_cell[half:]).mean()
    first_half, second_half, mixed, lam = knn.judge(p_cell, p_word, bucket, half)
    gain = 1 - second_half / before
    sh = np.arange(n) >= half
    parts = []
    first = (bucket >= 1 + 1 * 3) & (bucket < 1 + 2 * 3) & sh
    for cls, m in (("first bytes of words", first), ("places spoken for", (bucket > 0) & sh)):
        b0 = -np.log2(p_cell[m]).sum()
        b1 = -np.log2(mixed[m]).sum()
        parts.append("%s %.1f %% of the bits, %.2f %% fewer" % (cls, 100 * b0 / (before * (n - half)), 100 * (1 - b1 / b0)))
    knn.log("WORDS %s %s second half: cell %.4f, with the words %.4f: %.2f %% fewer bits; lambda mean %.3f; %s" % (
        name, tag, before, second_half, 100 * gain, lam[(bucket > 0) & sh].mean(), "; ".join(parts)))
    return gain


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enwik8", required=True)
    ap.add_argument("--keep", nargs="+", required=True)
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--small", type=float, default=0)
    ap.add_argument("--cache", default="")
    ap.add_argument("--piece", type=float, default=8)
    ap.add_argument("--limit", type=int, default=0, help="a quick check: only the first N bytes of valid and of the piece")
    args = ap.parse_args()
    threads = int(os.environ.get("OMP_NUM_THREADS", "1"))
    torch.set_num_threads(threads)
    data = open(args.enwik8, "rb").read()
    t0 = time.time()
    k0 = dyneval115.load(args.keep[0])[1]
    folder = args.cache or os.path.join(os.path.dirname(os.path.abspath(args.keep[0])), "..", "..", k0["cache"])
    pairs = k0["pairs"]
    train_end, (lo, hi), _ = cache.layout(data, k0["test"], args.small)
    if args.limit:
        hi = lo + args.limit
    voc = vocabulary(data[:train_end], args.vocab)
    knn.log("wordprobe119: a vocabulary of %d words (from %d MB of training text), %.0f s" % (
        len(voc), train_end // cache.MB, time.time() - t0))
    piece = int(args.piece * cache.MB)
    at = list(range(0, train_end - piece + 1, piece))[-1]
    begins = cache.doc_starts(data[:train_end])
    view = cache.View(data, begins, at, piece, train_end)
    pf = second114.features(view, pairs, folder)
    if args.limit:
        pf = knn.head(pf, args.limit)
    plesson = second114.Lesson(view, pf)
    px = view.x[:args.limit] if args.limit else view.x
    if args.limit:
        plesson.n = args.limit
    tplaces = Places(px, voc)
    u, q_end, q0 = counted(px, tplaces)
    knn.log("  training piece %d..%d MB: %d starts, %.1f %% of them a word of the vocabulary, %.1f %% another word (%.0f s)" % (
        at // cache.MB, (at + piece) // cache.MB, len(tplaces.starts), 100 * (tplaces.cls < tplaces.oov).mean(),
        100 * (tplaces.cls == tplaces.oov).mean(), time.time() - t0))
    models = []
    for path in args.keep:
        model, k = dyneval115.load(path)
        grab = knn.Grab(model)
        name = os.path.basename(path)
        h = knn.train_pass(model, grab, plesson, tplaces.starts).astype(np.float16)
        models.append((name, model, grab, h))
        knn.log("  %s: h at the starts of the piece (%.0f s)" % (name, time.time() - t0))
    del plesson, pf, view
    valid_t = cache.Text(data[lo:hi])
    feats = second114.split_features(folder, "valid", pairs)
    if args.limit:
        feats = knn.head(feats, args.limit)
    lesson = second114.Lesson(valid_t, feats)
    vx = valid_t.x
    vplaces = Places(vx, voc)
    results = {}
    for i, (name, model, grab, h) in enumerate(models):
        head = teach(h, tplaces.cls, len(voc) + 2, threads, passes=args.passes)
        models[i] = None
        del h
        ll, hv = knn.valid_pass(model, grab, lesson, vplaces.starts)
        p_cell = np.exp(ll)
        share, top = shares(head, hv, vplaces, vx, u, q_end, q0)
        with torch.no_grad():
            pnone = np.concatenate([F.softmax(head(torch.from_numpy(hv[r:r + 8192])), -1)[:, -1].double().numpy()
                                    for r in range(0, len(hv), 8192)])
        none_share = pnone[vplaces.nonword_starts] * q0[vx[vplaces.starts[vplaces.nonword_starts]]]
        with torch.no_grad():
            ce = sum(float(F.cross_entropy(head(torch.from_numpy(hv[r:r + 8192])),
                                           torch.from_numpy(vplaces.cls[r:r + 8192]), reduction="sum"))
                     for r in range(0, len(hv), 8192)) / len(hv)
        knn.log("  %s: cell %.4f bits on valid; the head on valid: %.3f nats a start (%.0f s)" % (
            name, -ll.mean() / math.log(2), ce, time.time() - t0))
        g = probe(name, p_cell, vplaces, share, top, none_share, vx, "words")
        rng = np.random.default_rng(1)
        perm = rng.permutation(len(hv))
        share_c, top_c = shares(head, hv[perm], vplaces, vx, u, q_end, q0)
        none_c = pnone[perm][vplaces.nonword_starts] * q0[vx[vplaces.starts[vplaces.nonword_starts]]]
        c = probe(name, p_cell, vplaces, share_c, top_c, none_c, vx, "control")
        results[name] = (g, c)
    g = float(np.mean([r[0] for r in results.values()]))
    c = float(np.mean([r[1] for r in results.values()]))
    knn.log("WORDS mean of the seeds: words %.2f %%, control %.2f %%: %s" % (
        100 * g, 100 * c, "teach the cell to name words" if g >= 0.01 and g - c >= 0.005 else "leave"))


if __name__ == "__main__":
    main()
