"""Stage 155: stage153/reader153.py with one more key, --attend N: every word of the run looks at the first N words of the
line of the point (the question), as point148.py teach --attend does.  Without the key it is reader153.py.

The second reader of stage 148 taught on a graphics card (or on the processor).  The reader, the aim and the order
of the teaching are those of stage148/point148.py teach (the form --raw: the words are given by the states of the
cell), and with the same seed on the processor the numbers are the same; but everything a step needs of a text is
kept once as tensors -- what was kept of the first reading (collect), the rows of the states of the words, the price
of copying every candidate -- so a step is a few indexings and the reader itself, and it can run on a card.  That
makes a wider reader (--hidden, --layers), more texts and more rounds affordable.  The pointer it writes is read by
point148.py read, unchanged.

    python reader155.py --first HEAD.pt --counts C --school S [S ...] --school-cache C [C ...] --plain P
        --plain-cache C --dev D [D ...] --dev-cache C [C ...] --probes P [P ...] --out AGAIN.pt
        [--hidden 64 --layers 1 --attend 0 --epochs 6 --device auto --tables same]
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

R = os.environ.get("MX_RESULTS") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
for stage in ("stage148", "stage146", "stage144", "stage141"):
    sys.path.insert(0, os.path.join(R, stage))
import point146 as P  # noqa: E402
import point148 as Q  # noqa: E402
import states144  # noqa: E402
from point144 import LN2  # noqa: E402


class Kept:
    """What a step needs of a text, as tensors: of every point that looks, what was kept of its first reading, the
    rows of the states of the cell before and after the words of its run, and for every candidate what copying it
    costs (minus infinity if it is not the beginning of what stands at the point)."""

    def __init__(self, points, cache, device, tables, words=None, attend=0):
        pts = cache["pts"]
        self.n = len(pts)
        back = np.empty((self.n, cache["s"].shape[1]), np.float32)
        for a in range(0, self.n, 16384):  # as point141.gain_of: a candidate counts if it is the beginning of the run
            lead, clen = cache["lead"][a:a + 16384].astype(np.int64), cache["clen"][a:a + 16384].astype(np.int64)
            own = np.take_along_axis(points.cum[pts[a:a + 16384]], clen, 1)
            back[a:a + 16384] = np.where(lead >= clen, -own, -np.inf)
        w = np.clip(cache["words"].astype(np.int64), 0, max(len(points.words) - 1, 0))
        put = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(device)
        self.none, self.s, self.there = put(cache["none"]), put(cache["s"]), put(cache["there"])
        self.idx, self.feats, self.asked = put(cache["idx"].astype(np.int64)), put(cache["feats"]), put(cache["asked"])
        self.back = put(back)
        self.before = torch.from_numpy(points.q_row[points.words[w]].astype(np.int64)).to(tables)
        self.after = torch.from_numpy(points.end_row[w].astype(np.int64)).to(tables)
        table = points.table if tables == torch.device("cpu") else np.ascontiguousarray(points.table)
        self.table = torch.from_numpy(table).to(tables)
        self.device = device
        if attend:  # point148.line_states: the first words of the line of the point that stand before it
            lw = words.line[pts][:, None] + np.arange(attend)[None, :]
            self.line_on = put(lw < points.before[pts][:, None])
            lw = np.clip(lw, 0, max(len(points.words) - 1, 0))
            self.line = torch.from_numpy(points.end_row[lw].astype(np.int64)).to(tables)

    def line_states(self, sel):
        """The states of the cell after the first words of the lines of the points sel [A, L, H], and which of them
        are there [A, L]."""
        on = self.line_on[sel]
        got = self.table[self.line[sel.to(self.table.device)]].to(self.device).float()
        return got * on[..., None], on

    def states(self, sel):
        """The states of the cell before and after the words of the runs of the points sel: [A, W, 2 * H]."""
        at = sel.to(self.table.device)
        both = torch.cat([self.table[self.before[at]], self.table[self.after[at]]], -1)
        return both.to(self.device).float()


def second(again, kept, sel):
    """The logarithms of the weights after the first reading and after the second, for the kept points sel
    (point148.second_reading on tensors)."""
    idx, s, none, there = kept.idx[sel], kept.s[sel], kept.none[sel], kept.there[sel]
    first = F.log_softmax(torch.cat([none[:, None], s], 1), -1)
    line, line_on = kept.line_states(sel) if again.attend else (None, None)
    more, dnone = again(kept.states(sel), kept.feats[sel].float(), kept.asked[sel], first[:, 1:].gather(1, idx),
                        there.gather(1, idx), line, line_on)
    return first, F.log_softmax(torch.cat([(none + dnone)[:, None], s.scatter_add(1, idx, more)], 1), -1)


def gain(kept, sel, logw):
    """point141.gain_of: the logarithm of what the mixture gives over the cell alone."""
    terms = torch.cat([torch.zeros(len(sel), 1, device=logw.device), kept.back[sel]], 1)
    return torch.logsumexp(logw + terms, -1)


@torch.no_grad()
def dev_score(again, kept, text, batch=1024):
    """As point148.score(read_again) and point148.first_choice: written, bits an answer, bits a byte of the text, and
    the share of the answers that begin with a word where the first choice is the first word of the answer."""
    points, cache, probes = text[0], text[1], text[4]
    out, tops = cache["out"].copy(), []
    for a in range(0, kept.n, batch):
        sel = torch.arange(a, min(a + batch, kept.n), device=kept.device)
        logw = second(again, kept, sel)[1]
        tops.append(logw[:, 1:].argmax(1).cpu().numpy())
        rows = np.arange(a, min(a + batch, kept.n))
        Q.put(points, out, cache["pts"][rows], logw.double().cpu().numpy(), cache["lead"][rows].astype(np.int64),
              cache["clen"][rows].astype(np.int64))
    top = np.concatenate(tops) if tops else np.zeros(0, np.int64)
    row = {int(points.at[p]): i for i, p in enumerate(cache["pts"])}
    sel = np.array([row[p["at"]] for p in probes if p["at"] in row and P.IS_WORD[points.x[p["at"]]]], dtype=np.int64)
    wordy = sum(bool(P.IS_WORD[points.x[p["at"]]]) for p in probes)
    hit = 0.0
    if len(sel):
        pts = cache["pts"][sel]
        lead, clen = cache["lead"][sel].astype(np.int64), cache["clen"][sel].astype(np.int64)
        right = cache["there"][sel] & (lead >= clen) & (clen == points.run[pts][:, None])
        hit = float(right[np.arange(len(sel)), top[sel]].sum())
    return Q.score(out, probes) + (100.0 * hit / max(wordy, 1),)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--first", required=True, help="the pointer of stage 146 that reads first")
    ap.add_argument("--counts", required=True)
    ap.add_argument("--school", nargs="+", required=True, help="the kept states of the taught parts of the schools")
    ap.add_argument("--school-cache", nargs="+", required=True, help="their first readings (point148.py collect)")
    ap.add_argument("--plain", required=True)
    ap.add_argument("--plain-cache", required=True)
    ap.add_argument("--dev", nargs="+", required=True)
    ap.add_argument("--dev-cache", nargs="+", required=True)
    ap.add_argument("--probes", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--kd", type=int, default=48)
    ap.add_argument("--qd", type=int, default=32)
    ap.add_argument("--fd", type=int, default=16)
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--attend", type=int, default=0, help="compare every word with so many words of the line")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--blocks", type=int, default=0, help="a trial: only so many blocks, picked at random")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto", help="auto: the card if there is one")
    ap.add_argument("--tables", default="same", choices=("same", "cpu"),
                    help="where the states of the cell are kept: on the device of the reader or in the memory of the machine")
    args = ap.parse_args()
    from cache114 import lm
    assert len(args.school) == len(args.school_cache)
    assert len(args.dev) == len(args.dev_cache) == len(args.probes)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    tables = device if args.tables == "same" else torch.device("cpu")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    first, _ = P.head_of(args.first)
    counts = P.counts_of(args.counts)
    t0 = time.time()

    def text_of(folder, path):
        points = states144.load(folder)
        return points, Q.load(path), None, P.Words(points, counts)

    texts, seen, tau, width, nf = [], [], None, None, None
    for f, c in list(zip(args.school, args.school_cache)) + [(args.plain, args.plain_cache)]:
        points, cache, _, words = text_of(f, c)
        if tau is None:
            tau, width, nf = float(cache["tau"]), int(cache["width"]), cache["feats"].shape[-1]
        assert float(cache["tau"]) == tau and int(cache["width"]) == width, "the first readings were kept differently"
        texts.append(Kept(points, cache, device, tables, words, args.attend))
        seen.append(int(cache["seen"]))
        del points, cache, words  # of a school only the tensors stay
    devs = [text_of(f, c) + (P.dev_probes(p),) for f, c, p in zip(args.dev, args.dev_cache, args.probes)]
    kept_devs = [Kept(d[0], d[1], device, tables, d[3], args.attend) for d in devs]
    again = Q.Again(first.dim, nf, first.hidden, width, args.hidden, args.kd, args.qd, args.fd, args.layers, True,
                    args.attend)
    again.to(device)

    def dev_line(scores):
        return "; ".join("%s: written %.1f %% of %d, an answer costs %.2f bits, all bytes %.4f, the first choice is right "
                         "at %.1f %%" % (os.path.basename(f.rstrip("/")), w, len(d[4]), b, a, c)
                         for f, d, (w, b, a, c) in zip(args.dev, devs, scores))

    lm.log("READER153: a second reader of %d weights (a run of %d words, both ways, %d units, %d layers, the states of "
           "the cell%s) on top of %s, on %s (the states on %s); the points that look: the schools %s, plain text %d of "
           "%d; loaded in %.0f s" % (
               sum(p.numel() for p in again.parameters()), width, args.hidden, args.layers,
               ", looks at %d words of the line" % args.attend if args.attend else "", os.path.basename(args.first),
               device, tables, " + ".join("%d of %d" % (t.n, n) for t, n in zip(texts[:-1], seen[:-1])), texts[-1].n,
               seen[-1], time.time() - t0))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    opt = torch.optim.Adam(again.parameters(), lr=args.lr)
    order = [(t, s) for t, text in enumerate(texts) for s in range(0, text.n - args.batch + 1, args.batch)]
    if args.blocks:
        order = [order[i] for i in sorted(rng.choice(len(order), min(args.blocks, len(order)), replace=False))]
    total, done, best, best_epoch = args.epochs * len(order), 0, None, 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        again.train()
        perms = [rng.permutation(text.n) for text in texts]
        got = [torch.zeros((), device=device) for _ in texts]
        count = [0] * len(texts)
        for i in rng.permutation(len(order)):
            t, s = order[i]
            sel = torch.from_numpy(np.sort(perms[t][s:s + args.batch])).to(device)
            for group in opt.param_groups:
                group["lr"] = args.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * done / total)))
            one, logw = second(again, texts[t], sel)
            g = gain(texts[t], sel, logw)
            opt.zero_grad()
            (-g.mean()).backward()
            nn.utils.clip_grad_norm_(again.parameters(), 1.0)
            opt.step()
            done += 1
            got[t] += (g.detach() - gain(texts[t], sel, one)).sum()
            count[t] += len(sel)
        again.eval()
        scores = [dev_score(again, k, d) for k, d in zip(kept_devs, devs)]
        lm.log("epoch %d taught (%.0f s): the second reading takes %s bits off a point of the schools that looks, %.4f "
               "off one of plain text" % (epoch, time.time() - t0, " and ".join(
                   "%.4f" % (got[t].item() / LN2 / max(count[t], 1)) for t in range(len(texts) - 1)),
                   got[-1].item() / LN2 / max(count[-1], 1)))
        mark = (float(np.mean([s[0] for s in scores])), -float(np.mean([s[1] for s in scores])))
        lm.log("epoch %d  dev: %s; on average written %.1f %%, an answer costs %.2f bits" % (
            epoch, dev_line(scores), mark[0], -mark[1]))
        if best is None or mark > best:
            best, best_epoch = mark, epoch
            torch.save(dict(model={k: v.cpu() for k, v in again.state_dict().items()}, shape=again.shape, epoch=epoch,
                            dev=[list(s) for s in scores], first=os.path.basename(args.first), tau=tau), args.out + ".new")
            os.replace(args.out + ".new", args.out)
    lm.log("READER153 teach done: kept epoch %d of %d (written %.1f %% of the dev answers on average, an answer costs "
           "%.2f bits): %s" % (best_epoch, args.epochs, best[0], -best[1], args.out))


if __name__ == "__main__":
    main()
