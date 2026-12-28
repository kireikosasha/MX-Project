"""Stage 203: the reader sees words.  The reader of the device (blind of stage 177) knows a word of the page and a
word of the question only by the states of the cell that reads bytes.  Here every word also gets a vector that was
counted or taught outside the reader and is not changed: the vector of a word of the page is added (through new
weights, zeros at the start) to what the reader makes of the states at that word, the vector of a word of the
question -- to what it makes of the state after that word.  With the new weights at zero the reader answers as blind
does; then it is taught further as the reader home of stage 199 was (tune199.py: the same school text of SQuAD, the
same blocks in the same order, the same step), so that home is its control.

    python word203.py tune --span BLIND.pt --vectors V.npz --counts C --school S [S ...] --school-cache C [C ...]
                           --dev D --dev-cache C --gold gold.json --out WORDS.pt [--epochs 4] [--blocks N]
    python word203.py read --span WORDS.pt --vectors V.npz --counts C --states S --cache C --out ANSWERS.jsonl
                           [--part dev]

V.npz: ids (the numbers of the words, point146.word_ids), vec (a row a word).  A word with no vector gets zeros.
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
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage177"))
import span177 as B  # noqa: E402  (it puts the stages of the pointer on the path)

S, P, CANDS, LN2, log = B.S, B.P, B.CANDS, B.LN2, B.log


class Wordy(B.Span):
    """The reader of stage 177 with a vector of every word of the page and of the question."""

    def __init__(self, vd, **shape):
        shape = {k: v for k, v in shape.items() if k != "vd"}
        super().__init__(**shape)
        self.kv, self.lv = nn.Linear(vd, self.kd, bias=False), nn.Linear(vd, self.kd, bias=False)
        nn.init.zeros_(self.kv.weight)
        nn.init.zeros_(self.lv.weight)
        self.shape.update(vd=vd)

    def forward(self, given, feats, asked, one, two, n, line=None, line_on=None, pv=None, qv=None):
        """span177.Span.forward; pv [A, N, vd]: the vectors of the words of the page, qv [A, L, vd]: of the words
        of the question."""
        assert self.attend, "the reader has to look at the words of the question"
        A, N = given.shape[:2]
        if self.blind:  # nothing of the first and the second reading
            asked, one, two = torch.zeros_like(asked), torch.zeros_like(one), torch.zeros_like(two)
        on = torch.arange(N, device=given.device)[None, :] < n[:, None]
        k = torch.tanh(self.kp(given) + self.kv(pv))
        parts = [k, torch.tanh(self.qp(asked))[:, None, :].expand(-1, N, -1), torch.tanh(self.fp(feats)),
                 (one.clamp(min=-20.0) / 10.0)[..., None], (two.clamp(min=-20.0) / 10.0)[..., None]]
        l = torch.tanh(self.lp(line) + self.lv(qv))
        sim = (k @ l.transpose(1, 2) / math.sqrt(self.kd)).masked_fill(~line_on[:, None, :], -1e9)
        has = line_on.any(1).float()[:, None, None]
        got = (torch.softmax(sim, -1) @ l) * has
        parts += [got, k * got, sim.max(-1, keepdim=True).values.clamp(min=-20.0) * has]
        x = torch.cat(parts, -1) * on[..., None]
        packed = pack_padded_sequence(x, n.cpu(), batch_first=True, enforce_sorted=False)
        h = pad_packed_sequence(self.gru(packed)[0], batch_first=True, total_length=N)[0]
        s = self.start(h).squeeze(-1).masked_fill(~on, float("-inf"))
        e = self.end(h).squeeze(-1).masked_fill(~on, float("-inf"))
        e = torch.cat([e, torch.full((A, self.longest - 1), float("-inf"), device=e.device)], 1)
        runs = s[:, :, None] + e.unfold(1, self.longest, 1)
        return F.log_softmax(runs.reshape(A, -1), -1).reshape(A, N, self.longest)


class Vectors:
    """The vectors of a file: row 0 is zeros (a word with no vector), every row has the length 1."""

    def __init__(self, path):
        k = np.load(path)
        order = np.argsort(k["ids"], kind="stable")
        self.ids, self.order = k["ids"][order], order
        vec = torch.from_numpy(k["vec"].astype(np.float32))
        vec = vec / vec.norm(dim=1, keepdim=True).clamp_min(1e-6)
        self.table = torch.cat([torch.zeros(1, vec.shape[1]), vec])
        self.name, self.vd = os.path.basename(path), vec.shape[1]

    def rows(self, text):
        """The row of the vector of every word of a kept text, and the share of the words that have one."""
        w = text[2].id
        at = np.minimum(np.searchsorted(self.ids, w), len(self.ids) - 1)
        hit = self.ids[at] == w
        return torch.from_numpy(np.where(hit, self.order[at] + 1, 0).astype(np.int64)), float(hit.mean())


class Kept(B.Kept):
    """span177.Kept, and the vectors of the words: of the page and of the question."""

    def __init__(self, text, attend, device, tables, vectors):
        super().__init__(text, attend, device, tables)
        rows, self.share = vectors.rows(text)
        self.vrow, self.vtab = rows.to(device), vectors.table.to(device)

    def batch(self, sel):
        out = super().batch(sel)
        n, line_on = out[5], out[7]
        t = torch.arange(int(n.max()), device=self.device)[None, :]
        w = (self.nw[sel][:, None] - n[:, None] + t).clamp(0, self.last)
        lw = self.line[sel][:, None] + torch.arange(self.attend, device=self.device)[None, :]
        qv = self.vtab[self.vrow[lw.clamp(0, self.last)]] * line_on[..., None]
        return out + (self.vtab[self.vrow[w]], qv)


def span_of(path, vectors, device):
    k = torch.load(path, weights_only=True, map_location="cpu")
    assert k["vectors"] == vectors.name, "the reader was taught with the vectors of %s" % k["vectors"]
    span = Wordy(**k["shape"])
    span.load_state_dict(k["model"])
    span.eval()
    for p in span.parameters():
        p.requires_grad_(False)
    return span.to(device), k


def tune(args):
    """tune199.tune with the vectors of the words; the new weights begin at zero."""
    assert len(args.school) == len(args.school_cache), "what the reader takes of every school"
    device, tables = B.devices_of(args)
    vectors = Vectors(args.vectors)
    k = torch.load(args.span, weights_only=True, map_location="cpu")
    span = Wordy(vectors.vd, **k["shape"])
    left = span.load_state_dict(k["model"], strict=False)
    assert sorted(left.missing_keys) == ["kv.weight", "lv.weight"] and not left.unexpected_keys, left
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    counts = P.counts_of(args.counts)
    with open(args.gold) as fh:
        gold = json.load(fh)
    texts, kept = [], []
    for f, c in list(zip(args.school, args.school_cache)) + [(args.dev, args.dev_cache)]:
        texts.append(S.text_of(f, c, counts))
        kept.append(Kept(texts[-1], span.attend, device, tables, vectors))
    dev, kdev = texts.pop(), kept.pop()
    rows = np.flatnonzero(dev[1]["part"] == "dev")
    assert len(rows) and all(str(u) in gold for u in dev[1]["uuid"][rows]), "the answers of the dev half"
    longest = span.longest
    for t in texts + [dev]:  # the reader came for such texts
        assert int(t[1]["longest"]) == longest and t[1]["asked"].shape[1] == k["shape"]["dim"]
        assert t[1]["feats"].shape[-1] == k["shape"]["nf"] and t[0].table.shape[1] == k["shape"]["state"]
    span = span.to(device)
    has = [np.unique(t[1]["tb"]) for t in texts]  # the answers that are runs among the candidates
    marks = []
    for t in texts:
        m = torch.zeros((len(t[1]["n"]), CANDS, longest), dtype=torch.bool)
        tb, ti, tj = (torch.from_numpy(t[1][name]) for name in ("tb", "ti", "tj"))
        m[tb, ti, tj - ti] = True
        marks.append(m.to(device))
    names = [os.path.basename(f.rstrip("/")) for f in args.school]
    log("WORD203 tune on %s: the reader %s of %d weights (epoch %d) gets the vectors of %s (%d numbers a word, %d "
        "new weights at zero; a word has a vector at %s of the places of the schools, at %.1f %% in %s) and is "
        "taught further on the answers of the schools that are runs among the candidates: %s; %d epochs, the step "
        "%g, the weights after the last epoch are kept; the %d answers of the dev half are for reading" % (
            device, os.path.basename(args.span), sum(p.numel() for p in span.parameters()) - 2 * span.kd * vectors.vd,
            k["epoch"], vectors.name, vectors.vd, 2 * span.kd * vectors.vd,
            ", ".join("%.1f %%" % (100 * kp.share) for kp in kept), 100 * kdev.share,
            os.path.basename(args.dev.rstrip("/")),
            " + ".join("%s %d of %d" % (name, len(h), len(t[1]["n"])) for name, h, t in zip(names, has, texts)),
            args.epochs, args.lr, len(rows)))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    def asked():
        span.eval()
        return B.marks_of(span, kdev, dev, rows, gold)

    t0 = time.time()
    em, f1 = asked()
    log("epoch 0, the reader as it came (%.0f s): the dev half: the exact match %.1f %%, F1 %.1f %% of %d answers" % (
        time.time() - t0, em, f1, len(rows)))
    opt = torch.optim.Adam(span.parameters(), lr=args.lr)
    order = [(t, s) for t, h in enumerate(has) for s in range(0, len(h) - args.batch + 1, args.batch)]
    if args.blocks:
        order = [order[i] for i in sorted(rng.choice(len(order), min(args.blocks, len(order)), replace=False))]
    total, done = args.epochs * len(order), 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        span.train()
        perms = [rng.permutation(h) for h in has]
        cost, seen = np.zeros(len(texts)), np.zeros(len(texts))
        for i in rng.permutation(len(order)):
            t, s = order[i]
            sel = torch.from_numpy(np.sort(perms[t][s:s + args.batch])).to(device)
            for group in opt.param_groups:
                group["lr"] = args.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * done / total)))
            lp = span(*kept[t].batch(sel))
            right = marks[t][sel][:, :lp.shape[1]]
            loss = -torch.logsumexp(lp.masked_fill(~right, float("-inf")).reshape(len(sel), -1), -1)
            opt.zero_grad()
            loss.mean().backward()
            nn.utils.clip_grad_norm_(span.parameters(), 1.0)
            opt.step()
            done += 1
            cost[t] += float(loss.detach().sum())
            seen[t] += len(sel)
        em, f1 = asked()
        log("epoch %d taught (%.0f s): a right run costs %.3f bits in the schools; the new weights: %.3f at the "
            "words of the page, %.3f at the words of the question (the root of the mean square); the dev half: the "
            "exact match %.1f %%, F1 %.1f %% of %d answers" % (
                epoch, time.time() - t0, cost.sum() / LN2 / max(seen.sum(), 1),
                float(span.kv.weight.detach().pow(2).mean().sqrt()),
                float(span.lv.weight.detach().pow(2).mean().sqrt()), em, f1, len(rows)))
    model = {name: v.detach().cpu().clone() for name, v in span.state_dict().items()}
    torch.save(dict(model=model, shape=span.shape, epoch=args.epochs, dev=[em, f1], vectors=vectors.name,
                    start=os.path.basename(args.span), start_epoch=k["epoch"], schools=names), args.out + ".new")
    os.replace(args.out + ".new", args.out)
    log("WORD203 tune done: the weights after epoch %d are kept (the exact match %.1f %%, F1 %.1f %% of the dev "
        "half): %s" % (args.epochs, em, f1, args.out))


def read(args):
    device, tables = B.devices_of(args)
    vectors = Vectors(args.vectors)
    span, k = span_of(args.span, vectors, device)
    text = S.text_of(args.states, args.cache, P.counts_of(args.counts))
    cache = text[1]
    assert int(cache["longest"]) == span.longest, "the readings were kept for runs of another length"
    rows = np.flatnonzero(cache["part"] == args.part) if args.part else np.arange(len(cache["n"]))
    kept = Kept(text, span.attend, device, tables, vectors)
    got = B.answers_of(span, kept, text, rows)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out + ".new", "w") as fh:
        for r, (said, lp, i, j) in zip(rows, got):
            fh.write(json.dumps(dict(uuid=str(cache["uuid"][r]), cond=str(cache["cond"][r]),
                                     part=str(cache["part"][r]), answer=said, logp=lp, first=i, last=j)) + "\n")
    os.replace(args.out + ".new", args.out)
    log("WORD203 %s reads %s: %d answers given (epoch %d, the vectors of %s; a word has a vector at %.1f %% of the "
        "places): %s" % (os.path.basename(args.span), os.path.basename(args.states.rstrip("/")), len(rows),
                         k["epoch"], vectors.name, 100 * kept.share, args.out))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    t = sub.add_parser("tune")
    t.add_argument("--span", required=True, help="the reader that is taught further (blind.pt of stage 177)")
    t.add_argument("--school", nargs="+", required=True, help="the kept states of the school texts")
    t.add_argument("--school-cache", nargs="+", required=True, help="what the reader takes of them (free186.py)")
    t.add_argument("--dev", required=True, help="the kept states of the text of the questions alone (alone8)")
    t.add_argument("--dev-cache", required=True)
    t.add_argument("--gold", required=True, help="the answers people gave (gold175.py)")
    t.add_argument("--epochs", type=int, default=4)
    t.add_argument("--batch", type=int, default=64)
    t.add_argument("--blocks", type=int, default=0, help="a trial: only so many blocks, picked at random")
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--seed", type=int, default=0)
    r = sub.add_parser("read")
    r.add_argument("--span", required=True)
    r.add_argument("--states", required=True)
    r.add_argument("--cache", required=True)
    r.add_argument("--part", help="only the answers of this half (a trial: dev)")
    for p in (t, r):
        p.add_argument("--vectors", required=True, help="ids, vec of words (counted in stage 201, or GloVe)")
        p.add_argument("--counts", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--device", default="auto", help="auto: the card if there is one")
        p.add_argument("--tables", default="same", choices=("same", "cpu"),
                       help="where the states of the cell are kept: on the device of the reader or in the memory")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    dict(tune=tune, read=read)[args.what](args)


if __name__ == "__main__":
    main()
