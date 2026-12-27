"""Stage 177: what the third reading stands on.  The reader of stage 175 (span175.py: a run of the words of the
page, where the answer begins and where it ends) is taught and read here with switches, one thing changed at a time:
  --blind    nothing of the first and the second reading is given to it: what the first reading asked with and the
             weights the two readings gave the words are zeros (the states of the cell and the numbers of the
             search stay);
  --pick     a part of the schools, with the probes of the schools (--school-probes): first -- only the questions
             that stand first under their pages, the layout of a question that stands alone; random -- as many
             questions of every school, taken at random;
  --layers   more layers.
It can also stand on a graphics card (--device; what the reader gets of a text is kept on the device and a block is
cut out of it there).  With no switch, on a processor, it does what span175.py does: the same numbers go into the
reader, the same numbers come out.  What the two readings give is collected by span175.py collect, unchanged.

    python span177.py teach --counts C --school S [S ...] --school-cache C [C ...] --dev D --dev-cache C
                            --gold gold.json --out SPAN.pt [--attend N] [--hidden H] [--layers L] [--epochs E]
                            [--blind] [--pick first|random --school-probes PROBES [PROBES ...]]
                            [--device auto] [--tables same]
    python span177.py read --span SPAN.pt --counts C --states S --cache C --out ANSWERS.jsonl [--part dev]
                           [--device auto]

The kept weights of span175.py are read too (one layer, not blind).
"""
import argparse
import collections
import json
import math
import os
import sys
import time
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage175"))
import span175 as S  # noqa: E402  (it puts the stages of the pointer on the path)

P, CANDS, LN2 = S.P, S.CANDS, S.LN2
log = S.log
warnings.filterwarnings("ignore", message="The given NumPy array is not writable")  # the kept states are only read


class Span(S.Span):
    """The reader of stage 175, on any device, with one layer or more."""

    def __init__(self, dim, nf, state, hidden=128, kd=64, qd=32, fd=16, attend=0, longest=16, layers=1, blind=False):
        super().__init__(dim, nf, state, hidden, kd, qd, fd, attend, longest)
        if layers > 1:
            self.gru = nn.GRU(self.gru.input_size, hidden, num_layers=layers, batch_first=True, bidirectional=True)
        self.blind = bool(blind)
        self.shape.update(layers=layers, blind=self.blind)

    def forward(self, given, feats, asked, one, two, n, line=None, line_on=None):
        """span175.Span.forward, with everything made on the device of what comes in."""
        A, N = given.shape[:2]
        if self.blind:  # nothing of the first and the second reading
            asked, one, two = torch.zeros_like(asked), torch.zeros_like(one), torch.zeros_like(two)
        on = torch.arange(N, device=given.device)[None, :] < n[:, None]
        k = torch.tanh(self.kp(given))
        parts = [k, torch.tanh(self.qp(asked))[:, None, :].expand(-1, N, -1), torch.tanh(self.fp(feats)),
                 (one.clamp(min=-20.0) / 10.0)[..., None], (two.clamp(min=-20.0) / 10.0)[..., None]]
        if self.attend:
            l = torch.tanh(self.lp(line))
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


def span_of(path, device):
    k = torch.load(path, weights_only=True, map_location="cpu")
    span = Span(**k["shape"])
    span.load_state_dict(k["model"])
    span.eval()
    for p in span.parameters():
        p.requires_grad_(False)
    return span.to(device), k


class Kept:
    """What the third reader gets of a text (span175.text_of), on a device: batch(sel) is span175.batch_of."""

    def __init__(self, text, attend, device, tables):
        points, cache, words = text[:3]
        put = lambda a, d=device: torch.from_numpy(np.ascontiguousarray(a)).to(d)
        self.device, self.attend, self.rows = device, attend, len(cache["n"])
        self.last = max(len(points.words) - 1, 0)
        self.before = put(points.q_row[points.words].astype(np.int64), tables)
        self.after = put(points.end_row.astype(np.int64), tables)
        self.table = put(points.table, tables)
        self.n, self.nw = put(cache["n"].astype(np.int64)), put(cache["nw"].astype(np.int64))
        self.one, self.two = put(cache["one"]), put(cache["two"])
        self.feats, self.asked = put(cache["feats"]), put(cache["asked"])
        if attend:
            self.line = put(words.line[cache["pts"]].astype(np.int64))

    def states(self, rows):
        return self.table[rows.to(self.table.device)].to(self.device).float()

    def batch(self, sel):
        n = self.n[sel].clamp(min=1)
        t = torch.arange(int(n.max()), device=self.device)[None, :]
        c = (n[:, None] - 1 - t).clamp(0, CANDS - 1)  # the candidate that is the word t of the page
        w = (self.nw[sel][:, None] - n[:, None] + t).clamp(0, self.last).to(self.before.device)
        given = torch.cat([self.states(self.before[w]), self.states(self.after[w])], -1)
        feats = self.feats[sel].gather(1, c[..., None].expand(-1, -1, self.feats.shape[-1])).float()
        line, line_on = None, None
        if self.attend:
            lw = self.line[sel][:, None] + torch.arange(self.attend, device=self.device)[None, :]
            line_on = lw < self.nw[sel][:, None]
            line = self.states(self.after[lw.clamp(0, self.last).to(self.after.device)]) * line_on[..., None]
        return given, feats, self.asked[sel], self.one[sel].gather(1, c), self.two[sel].gather(1, c), n, line, line_on


@torch.no_grad()
def answers_of(span, kept, text, rows, batch=64):
    """span175.answers_of, the reader on its device."""
    points, cache, _, starts = text
    x, out = np.asarray(points.x), {}
    for s in range(0, len(rows), batch):
        sel = np.sort(rows[s:s + batch])
        sel = sel[cache["n"][sel] > 0]
        if not len(sel):
            continue
        lp = span(*kept.batch(torch.from_numpy(sel).to(kept.device))).cpu()
        best = lp.reshape(len(sel), -1).argmax(1).numpy()
        for b, r in enumerate(sel):
            i, d = divmod(int(best[b]), span.longest)
            f = int(cache["nw"][r] - cache["n"][r])
            out[int(r)] = (S.plain(x[starts[f + i]:points.ends[f + i + d]]), float(lp[b, i, d]), i, i + d)
    return [out.get(int(r), ("", float("-inf"), -1, -1)) for r in rows]


def marks_of(span, kept, text, rows, gold):
    cache = text[1]
    got = [S.scores_of(a[0], gold[str(cache["uuid"][r])]) for a, r in zip(answers_of(span, kept, text, rows), rows)]
    return 100.0 * float(np.mean([g[0] for g in got])), 100.0 * float(np.mean([g[1] for g in got]))


def devices_of(args):
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    return device, device if args.tables == "same" else torch.device("cpu")


def kept_of(text, attend, device, tables):
    kept = Kept(text, attend, device, tables)
    if tables.type != "cpu":
        text[0].table = None  # the states are on the card: the memory of the machine is short
    return kept


def teach(args):
    assert len(args.school) == len(args.school_cache), "what the readings give for every school"
    device, tables = devices_of(args)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    counts = P.counts_of(args.counts)
    with open(args.gold) as fh:
        gold = json.load(fh)
    texts, kept, state = [], [], None
    for f, c in list(zip(args.school, args.school_cache)) + [(args.dev, args.dev_cache)]:
        texts.append(S.text_of(f, c, counts))
        state = texts[-1][0].table.shape[1]
        kept.append(kept_of(texts[-1], args.attend, device, tables))
    dev, kdev = texts.pop(), kept.pop()
    rows = np.flatnonzero(dev[1]["part"] == "dev")
    assert len(rows) and all(str(u) in gold for u in dev[1]["uuid"][rows]), "the answers of the dev half"
    longest = int(texts[0][1]["longest"])
    span = Span(texts[0][1]["asked"].shape[1], texts[0][1]["feats"].shape[-1], state, args.hidden, args.kd, args.qd,
                args.fd, args.attend, longest, args.layers, args.blind).to(device)
    has = [np.unique(t[1]["tb"]) for t in texts]  # the answers that are runs among the candidates
    if args.pick != "all":
        assert args.school_probes and len(args.school_probes) == len(texts), "the probes of every school"
        pick = np.random.default_rng(args.seed + 1000)  # not the generator of the teaching
        for i, (path, t) in enumerate(zip(args.school_probes, texts)):
            with open(path) as fh:
                nth = {p["at"]: p["nth"] for p in map(json.loads, fh)}
            first = has[i][np.array([nth[int(a)] == 0 for a in t[1]["at"][has[i]]], dtype=bool)]
            has[i] = first if args.pick == "first" else np.sort(pick.choice(has[i], len(first), replace=False))
    marks = []
    for t in texts:
        m = torch.zeros((len(t[1]["n"]), CANDS, longest), dtype=torch.bool)
        m[torch.from_numpy(t[1]["tb"]), torch.from_numpy(t[1]["ti"]), torch.from_numpy(t[1]["tj"] - t[1]["ti"])] = True
        marks.append(m.to(device))
    log("SPAN177 teach on %s (the states of the cell on %s): a third reader of %d weights (both ways, %d units, %d "
        "layer%s%s%s; a run holds at most %d words) on the answers of the schools that are runs among the candidates%s: "
        "%s; the epoch is chosen by the %d answers of the dev half of %s" % (
            device, tables, sum(p.numel() for p in span.parameters()), args.hidden, args.layers,
            "" if args.layers == 1 else "s", ", looks at %d words of the question" % args.attend if args.attend else "",
            ", gets nothing of the two readings" if args.blind else "", longest,
            dict(all="", first=" and stand first under their pages",
                 random=" (as many as stand first under their pages, taken at random)")[args.pick], " + ".join("%d of %d" % (len(h), len(t[1]["n"])) for h, t in zip(has, texts)), len(rows),
            os.path.basename(args.dev.rstrip("/"))))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    opt = torch.optim.Adam(span.parameters(), lr=args.lr)
    order = [(t, s) for t, h in enumerate(has) for s in range(0, len(h) - args.batch + 1, args.batch)]
    if args.blocks:
        order = [order[i] for i in sorted(rng.choice(len(order), min(args.blocks, len(order)), replace=False))]
    total, done, best, best_epoch = args.epochs * len(order), 0, None, 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        span.train()
        perms = [rng.permutation(h) for h in has]
        cost, seen = torch.zeros((), device=device), 0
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
            cost += loss.detach().sum()
            seen += len(sel)
        span.eval()
        em, f1 = marks_of(span, kdev, dev, rows, gold)
        log("epoch %d taught (%.0f s): a right run costs %.3f bits in the schools; the dev half: the exact match "
            "%.1f %%, F1 %.1f %% of %d answers" % (
                epoch, time.time() - t0, cost.item() / LN2 / max(seen, 1), em, f1, len(rows)))
        if best is None or (em, f1) > best:
            best, best_epoch = (em, f1), epoch
            model = {k: v.cpu() for k, v in span.state_dict().items()}
            torch.save(dict(model=model, shape=span.shape, epoch=epoch, dev=[em, f1]), args.out + ".new")
            os.replace(args.out + ".new", args.out)
    log("SPAN177 teach done: kept epoch %d of %d (the exact match %.1f %%, F1 %.1f %% of the dev half): %s" % (
        best_epoch, args.epochs, best[0], best[1], args.out))


def read(args):
    device, tables = devices_of(args)
    span, k = span_of(args.span, device)
    text = S.text_of(args.states, args.cache, P.counts_of(args.counts))
    cache = text[1]
    assert int(cache["longest"]) == span.longest, "the readings were kept for runs of another length"
    rows = np.flatnonzero(cache["part"] == args.part) if args.part else np.arange(len(cache["n"]))
    got = answers_of(span, Kept(text, span.attend, device, tables), text, rows)
    reach = np.zeros(len(cache["n"]), dtype=bool)
    reach[cache["tb"]] = True
    begins = collections.defaultdict(set)  # the words where a right run begins
    for b, i in zip(cache["tb"], cache["ti"]):
        begins[int(b)].add(int(i))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    begun, pointed = [], []
    with open(args.out + ".new", "w") as fh:
        for r, (said, lp, i, j) in zip(rows, got):
            n = int(cache["n"][r])
            top = n - 1 - int(np.argmax(cache["two"][r][:max(n, 1)]))  # the word the device gives the most weight
            begun.append(i in begins[int(r)])
            pointed.append(bool(n) and top in begins[int(r)])
            fh.write(json.dumps(dict(
                uuid=str(cache["uuid"][r]), cond=str(cache["cond"][r]), part=str(cache["part"][r]), answer=said,
                logp=lp, first=i, last=j, reach=bool(reach[r]), begins=begun[-1], pointed=pointed[-1],
                none=float(np.exp(cache["none2"][r])), judge=float(cache["judge"][r]))) + "\n")
    os.replace(args.out + ".new", args.out)
    log("SPAN177 %s reads %s: %d answers given (epoch %d); the answer is in reach at %.1f %%, the run begins where a "
        "right one does at %.1f %%, the device's first choice does at %.1f %%: %s" % (
            os.path.basename(args.span), os.path.basename(args.states.rstrip("/")), len(rows), k["epoch"],
            100.0 * reach[rows].mean(), 100.0 * float(np.mean(begun)), 100.0 * float(np.mean(pointed)), args.out))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    t = sub.add_parser("teach")
    t.add_argument("--counts", required=True)
    t.add_argument("--school", nargs="+", required=True, help="the kept states of the schools")
    t.add_argument("--school-cache", nargs="+", required=True, help="what the readings give at their answers")
    t.add_argument("--dev", required=True, help="the kept states of the text an epoch is chosen by")
    t.add_argument("--dev-cache", required=True)
    t.add_argument("--gold", required=True, help="the answers people gave (gold175.py)")
    t.add_argument("--out", required=True)
    t.add_argument("--attend", type=int, default=0, help="compare every word with so many words of the question")
    t.add_argument("--hidden", type=int, default=128)
    t.add_argument("--layers", type=int, default=1)
    t.add_argument("--blind", action="store_true", help="nothing of the first and the second reading is given")
    t.add_argument("--pick", default="all", choices=("all", "first", "random"),
                   help="first: only the questions that stand first under their pages; random: as many, at random")
    t.add_argument("--school-probes", nargs="+", metavar="PROBES", help="the probes of every school (for --pick)")
    t.add_argument("--kd", type=int, default=64)
    t.add_argument("--qd", type=int, default=32)
    t.add_argument("--fd", type=int, default=16)
    t.add_argument("--epochs", type=int, default=5)
    t.add_argument("--batch", type=int, default=64)
    t.add_argument("--blocks", type=int, default=0, help="a trial: only so many blocks, picked at random")
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--seed", type=int, default=0)
    r = sub.add_parser("read")
    r.add_argument("--span", required=True)
    r.add_argument("--counts", required=True)
    r.add_argument("--states", required=True)
    r.add_argument("--cache", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--part", help="only the answers of this half (a trial: dev)")
    for p in (t, r):
        p.add_argument("--device", default="auto", help="auto: the card if there is one")
        p.add_argument("--tables", default="same", choices=("same", "cpu"),
                       help="where the states of the cell are kept: on the device of the reader or in the memory")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    return dict(teach=teach, read=read)[args.what](args)


if __name__ == "__main__":
    main()
