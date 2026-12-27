"""Stage 175: the pointer gives a run of words -- a third reading that ends the answer.  The device of stage 168
(the frozen cell, the first reading first5, the second reader shuf5) follows the bytes of a right answer, but the byte
after the answer is left to the cell, and the cell never expects it: by itself the device would write on.  Here a
third small reader goes over the words of the page that stand before the question's end (the candidates of the
pointer, at most 256, in the order of the text and back) and says which run of them is the answer: where it begins
and where it ends.  For every word it gets what the second reader gets -- the states of the cell before and after
the word, the numbers of the search, what the first reading asked with -- and the weights the first and the second
reading gave the word; it may also compare every word with the words of the question (--attend N).  A run holds at
most --longest words; the probability of a run is exp(start + end) over all the runs of the page.  It is taught on
the questions of a school: the runs whose text is the answer (by the rules of SQuAD: case, punctuation and articles
do not count) share the probability.  Nothing of the device is changed and the cell is not run: its states are kept
by states144.py.

The answer the device gives is the text of the best run; it is scored the way SQuAD scores: the exact match and F1
against every answer people gave (gold175.py).

    python span175.py collect --first F.pt --again A.pt [--judge J.pt] --counts C --states S --probes P.jsonl
                              --out CACHE.npz
    python span175.py teach --school S [S ...] --school-cache C [C ...] --dev D --dev-cache C --gold gold.json
                            --out SPAN.pt [--attend N] [--hidden H] [--epochs E] [--blocks B]
    python span175.py read --span SPAN.pt --counts C --states S --cache C --out ANSWERS.jsonl [--part dev]
"""
import argparse
import collections
import json
import math
import os
import re
import string
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

HERE = os.path.dirname(os.path.abspath(__file__))
for stage in ("stage148", "stage146", "stage144", "stage141"):
    sys.path.insert(0, os.path.join(HERE, "..", stage))
import point146 as P  # noqa: E402
import point148  # noqa: E402
import states144  # noqa: E402
from point141 import CANDS  # noqa: E402

LN2 = math.log(2)
PUNCT = set(string.punctuation)
T0 = time.time()


def log(s):
    print("%s (%.0f s)" % (s, time.time() - T0), flush=True)


# ---- the rules of SQuAD v1.1 (evaluate-v1.1.py) ----

def norm(s):
    s = "".join(ch for ch in s.lower() if ch not in PUNCT)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def f1_of(answer, gold):
    a, g = norm(answer).split(), norm(gold).split()
    same = sum((collections.Counter(a) & collections.Counter(g)).values())
    if same == 0:
        return 0.0
    precision, recall = same / len(a), same / len(g)
    return 2 * precision * recall / (precision + recall)


def scores_of(answer, golds):
    """The exact match and F1 of an answer against the answers people gave: the best over them."""
    return (float(any(norm(answer) == norm(g) for g in golds)), max(f1_of(answer, g) for g in golds))


def plain(b):
    """The bytes of a page as they were before text145.escape."""
    s = bytes(b).decode("utf-8", "replace")
    return s.replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", '"').replace("&amp;", "&")


# ---- the third reader ----

class Span(nn.Module):
    def __init__(self, dim, nf, state, hidden=128, kd=64, qd=32, fd=16, attend=0, longest=16):
        """dim: the width of what the first reading asks with; nf: the numbers of the search; state: the width of
        the cell's state; attend: how many words of the question every word is compared with (0: none); longest:
        the words a run holds at most."""
        super().__init__()
        self.shape = dict(dim=dim, nf=nf, state=state, hidden=hidden, kd=kd, qd=qd, fd=fd, attend=attend,
                          longest=longest)
        self.attend, self.kd, self.longest = attend, kd, longest
        self.kp, self.qp, self.fp = nn.Linear(2 * state, kd), nn.Linear(dim, qd), nn.Linear(nf, fd)
        gin = kd + qd + fd + 2
        if attend:
            self.lp = nn.Linear(state, kd)
            gin += 2 * kd + 1
        self.gru = nn.GRU(gin, hidden, batch_first=True, bidirectional=True)
        self.start, self.end = nn.Linear(2 * hidden, 1), nn.Linear(2 * hidden, 1)

    def forward(self, given, feats, asked, one, two, n, line=None, line_on=None):
        """All in the order of the text; the first n words of a row are there.  given [A, N, 2 * state], feats
        [A, N, nf], asked [A, dim], one and two [A, N]: the logarithms of the weights of the two readings, n [A]
        (at least 1); line [A, L, state], line_on [A, L]: the words of the question.  The log-probability of every
        run [A, N, longest]: [a, i, d] is the run that begins at the word i and holds d + 1 words."""
        A, N = given.shape[:2]
        on = torch.arange(N)[None, :] < n[:, None]
        k = torch.tanh(self.kp(given))
        parts = [k, torch.tanh(self.qp(asked))[:, None, :].expand(-1, N, -1), torch.tanh(self.fp(feats)),
                 (one.clamp(min=-20.0) / 10.0)[..., None], (two.clamp(min=-20.0) / 10.0)[..., None]]
        if self.attend:  # every word looks at the words of the question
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
        e = torch.cat([e, torch.full((A, self.longest - 1), float("-inf"))], 1)
        runs = s[:, :, None] + e.unfold(1, self.longest, 1)  # [A, N, longest]: start i, end i + d
        return F.log_softmax(runs.reshape(A, -1), -1).reshape(A, N, self.longest)


def span_of(path):
    k = torch.load(path, weights_only=True, map_location="cpu")
    span = Span(**k["shape"])
    span.load_state_dict(k["model"])
    span.eval()
    for p in span.parameters():
        p.requires_grad_(False)
    return span, k


# ---- what the two readings give at the answers ----

def runs_of(points, starts, x, lo, at, answer, first, last, longest):
    """The runs of the words first..last-1 (numbers among the words of the text) whose text is the answer: the
    answer is looked for in the bytes lo..at-1; a run is the words that stand inside a place where it is found.
    Pairs (the number of the first word, the number of the last word)."""
    want, out, o = norm(plain(answer)), [], x.find(answer, lo, at)
    while o >= 0 and want:
        i = int(np.searchsorted(starts, o, side="left"))
        j = int(np.searchsorted(points.ends, o + len(answer), side="right")) - 1
        if first <= i <= j < last and j - i < longest and norm(plain(x[starts[i]:points.ends[j]])) == want:
            out.append((i, j))
        o = x.find(answer, o + 1, at)
    return out


@torch.no_grad()
def collect(args):
    first, _ = P.head_of(args.first)
    again, kept = point148.again_of(args.again)
    judge = point148.again_of(args.judge) if args.judge else None
    points = states144.load(args.states)
    words = P.Words(points, P.counts_of(args.counts))
    with open(args.probes) as fh:
        probes = sorted(map(json.loads, fh), key=lambda p: p["at"])
    where = {int(a): i for i, a in enumerate(points.at)}
    pts_all = np.array([where[p["at"]] for p in probes], dtype=np.int64)
    assert (np.diff(pts_all) > 0).all(), "two answers stand at one place"
    made = P.keys_of(first, points)
    x = np.asarray(points.x).tobytes()
    starts = points.at[points.words]
    keep = collections.defaultdict(list)
    for s in range(0, len(probes), args.batch):
        pts = pts_all[s:s + args.batch]
        none, sc, asked, feats, cand, there, _, _ = point148.first_reading(first, points, words, pts, made)
        one = F.log_softmax(torch.cat([none[:, None], sc], 1), -1)
        two = point148.both_readings(first, again, points, words, pts, made, kept["tau"])[1]
        n = there.sum(1)
        assert (there == (np.arange(CANDS)[None, :] < n[:, None])).all(), "the candidates are not the last words"
        nw = points.before[pts]
        assert (cand[:, 0] == nw - 1)[n > 0].all()
        for b, p in enumerate(probes[s:s + args.batch]):
            a0, a1 = p["at"], p["at"] + p["length"]
            assert x[a0:a1] == p["obj"].encode(), "the answer does not stand where the probes say"
            f = int(nw[b] - n[b])  # the first candidate, as a word of the text
            got = runs_of(points, starts, x, int(starts[f]) if n[b] else a0, a0, x[a0:a1], f, int(nw[b]),
                          args.longest)
            for i, j in got:
                keep["tb"].append(s + b)
                keep["ti"].append(i - f)
                keep["tj"].append(j - f)
        keep["pts"].append(pts)
        keep["nw"].append(nw)
        keep["n"].append(n)
        keep["one"].append(one[:, 1:].numpy())
        keep["two"].append(two[:, 1:].numpy())
        keep["none1"].append(one[:, 0].numpy())
        keep["none2"].append(two[:, 0].numpy())
        keep["asked"].append(asked.numpy())
        keep["feats"].append(feats.numpy().astype(np.float16))
        if judge:
            said = point148.both_readings(first, judge[0], points, words, pts, made, judge[1]["tau"])[1]
            keep["judge"].append(said[:, 0].exp().numpy())
    cache = {k: np.concatenate(v) for k, v in keep.items() if k not in ("tb", "ti", "tj")}
    for k in ("tb", "ti", "tj"):
        cache[k] = np.array(keep[k], dtype=np.int64)
    if not judge:
        cache["judge"] = np.full(len(probes), np.nan, dtype=np.float32)
    for k in ("uuid", "cond", "part"):
        cache[k] = np.array([str(p.get(k, "")) for p in probes])
    cache["at"] = np.array([p["at"] for p in probes], dtype=np.int64)
    cache["longest"] = np.int64(args.longest)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(args.out, **cache)
    reach = len(np.unique(cache["tb"]))
    log("SPAN175 collect %s: %d answers, the answer is a run of at most %d words among the candidates at %d of them "
        "(%.1f %%), %d runs; a page gives %.0f candidates on average; the device gives \"none of them\" %.2f of the "
        "weight on average: %s" % (
            os.path.basename(args.states.rstrip("/")), len(probes), args.longest, reach,
            100.0 * reach / max(len(probes), 1), len(cache["tb"]), cache["n"].mean(),
            float(np.exp(cache["none2"]).mean()), args.out))


def load(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def text_of(folder, path, counts):
    points = states144.load(folder)
    cache = load(path)
    words = P.Words(points, counts)
    for name in ("cum", "bytes", "inside"):  # what only the mixture needs: 0.4 GB a school text
        delattr(points, name)
    return points, cache, words, points.at[points.words]


def batch_of(span, text, sel):
    """What the third reader gets for the answers sel of a text (in the order of the text), and how many words each
    page gives."""
    points, cache, words = text[:3]
    n = np.maximum(cache["n"][sel].astype(np.int64), 1)
    N = int(n.max())
    t = np.arange(N)[None, :]
    c = np.clip(n[:, None] - 1 - t, 0, CANDS - 1)  # the candidate that is the word t of the page
    w = cache["nw"][sel][:, None] - n[:, None] + t  # the same word among the words of the text
    take = lambda a: torch.from_numpy(np.take_along_axis(a[sel], c, 1).astype(np.float32))
    feats = torch.from_numpy(np.take_along_axis(cache["feats"][sel], c[..., None], 1).astype(np.float32))
    line, line_on = None, None
    if span.attend:
        line, line_on = (torch.from_numpy(a) for a in point148.line_states(points, words, cache["pts"][sel], span.attend))
    return (torch.from_numpy(point148.raw_states(points, w)), feats, torch.from_numpy(cache["asked"][sel]),
            take(cache["one"]), take(cache["two"]), torch.from_numpy(n), line, line_on)


@torch.no_grad()
def answers_of(span, text, rows, batch=64):
    """For the answers rows of a text: the text of the best run, its log-probability, its first and last word (as
    words of the page).  Where a page gives no candidates the answer is empty."""
    points, cache, _, starts = text
    x, out = np.asarray(points.x), {}
    for s in range(0, len(rows), batch):
        sel = np.sort(rows[s:s + batch])
        sel = sel[cache["n"][sel] > 0]
        if not len(sel):
            continue
        lp = span(*batch_of(span, text, sel))
        best = lp.reshape(len(sel), -1).argmax(1).numpy()
        for b, r in enumerate(sel):
            i, d = divmod(int(best[b]), span.longest)
            f = int(cache["nw"][r] - cache["n"][r])
            said = plain(x[starts[f + i]:points.ends[f + i + d]])
            out[int(r)] = (said, float(lp[b, i, d]), i, i + d)
    return [out.get(int(r), ("", float("-inf"), -1, -1)) for r in rows]


def marks_of(span, text, rows, gold):
    """The exact match and F1 (per cent) of the answers the reader gives for the rows of a text."""
    cache = text[1]
    got = [scores_of(a[0], gold[str(cache["uuid"][r])]) for a, r in zip(answers_of(span, text, rows), rows)]
    return 100.0 * float(np.mean([g[0] for g in got])), 100.0 * float(np.mean([g[1] for g in got]))


def teach(args):
    assert len(args.school) == len(args.school_cache), "what the readings give for every school"
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    counts = P.counts_of(args.counts)
    texts = [text_of(f, c, counts) for f, c in zip(args.school, args.school_cache)]
    dev = text_of(args.dev, args.dev_cache, counts)
    with open(args.gold) as fh:
        gold = json.load(fh)
    rows = np.flatnonzero(dev[1]["part"] == "dev")
    assert len(rows) and all(str(u) in gold for u in dev[1]["uuid"][rows]), "the answers of the dev half"
    longest = int(texts[0][1]["longest"])
    span = Span(texts[0][1]["asked"].shape[1], texts[0][1]["feats"].shape[-1], texts[0][0].table.shape[1],
                args.hidden, args.kd, args.qd, args.fd, args.attend, longest)
    has = [np.unique(t[1]["tb"]) for t in texts]  # the answers that are runs among the candidates
    marks = [np.zeros((len(t[1]["n"]), CANDS, longest), dtype=bool) for t in texts]
    for t, m in zip(texts, marks):
        m[t[1]["tb"], t[1]["ti"], t[1]["tj"] - t[1]["ti"]] = True
    log("SPAN175 teach: a third reader of %d weights (both ways, %d units%s; a run holds at most %d words) on the "
        "answers of the schools that are runs among the candidates: %s; the epoch is chosen by the %d answers of the "
        "dev half of %s" % (
            sum(p.numel() for p in span.parameters()), args.hidden,
            ", looks at %d words of the question" % args.attend if args.attend else "", longest,
            " + ".join("%d of %d" % (len(h), len(t[1]["n"])) for h, t in zip(has, texts)), len(rows),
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
        cost, seen = 0.0, 0
        for i in rng.permutation(len(order)):
            t, s = order[i]
            sel = np.sort(perms[t][s:s + args.batch])
            for group in opt.param_groups:
                group["lr"] = args.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * done / total)))
            lp = span(*batch_of(span, texts[t], sel))
            right = torch.from_numpy(marks[t][sel][:, :lp.shape[1]])
            loss = -torch.logsumexp(lp.masked_fill(~right, float("-inf")).reshape(len(sel), -1), -1)
            opt.zero_grad()
            loss.mean().backward()
            nn.utils.clip_grad_norm_(span.parameters(), 1.0)
            opt.step()
            done += 1
            cost += loss.sum().item()
            seen += len(sel)
        span.eval()
        em, f1 = marks_of(span, dev, rows, gold)
        log("epoch %d taught (%.0f s): a right run costs %.3f bits in the schools; the dev half: the exact match "
            "%.1f %%, F1 %.1f %% of %d answers" % (epoch, time.time() - t0, cost / LN2 / max(seen, 1), em, f1, len(rows)))
        if best is None or (em, f1) > best:
            best, best_epoch = (em, f1), epoch
            torch.save(dict(model=span.state_dict(), shape=span.shape, epoch=epoch, dev=[em, f1]), args.out + ".new")
            os.replace(args.out + ".new", args.out)
    log("SPAN175 teach done: kept epoch %d of %d (the exact match %.1f %%, F1 %.1f %% of the dev half): %s" % (
        best_epoch, args.epochs, best[0], best[1], args.out))


def read(args):
    span, kept = span_of(args.span)
    text = text_of(args.states, args.cache, P.counts_of(args.counts))
    cache = text[1]
    assert int(cache["longest"]) == span.longest, "the readings were kept for runs of another length"
    rows = np.flatnonzero(cache["part"] == args.part) if args.part else np.arange(len(cache["n"]))
    got = answers_of(span, text, rows)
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
    log("SPAN175 %s reads %s: %d answers given (epoch %d); the answer is in reach at %.1f %%, the run begins where a "
        "right one does at %.1f %%, the device's first choice does at %.1f %%: %s" % (
            os.path.basename(args.span), os.path.basename(args.states.rstrip("/")), len(rows), kept["epoch"],
            100.0 * reach[rows].mean(), 100.0 * float(np.mean(begun)), 100.0 * float(np.mean(pointed)), args.out))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--first", required=True, help="the first reading (stage 146)")
    c.add_argument("--again", required=True, help="the second reader (stage 148)")
    c.add_argument("--judge", help="a judge: a second reader whose weight of \"none of them\" is kept")
    c.add_argument("--counts", required=True, help="the word counts of the taught part of enwik8 (stage 146)")
    c.add_argument("--states", required=True, help="the kept states of a text")
    c.add_argument("--probes", required=True, help="where the answers of the text stand")
    c.add_argument("--out", required=True)
    c.add_argument("--longest", type=int, default=16, help="the words a run holds at most")
    c.add_argument("--batch", type=int, default=64)
    t = sub.add_parser("teach")
    t.add_argument("--counts", required=True)
    t.add_argument("--school", nargs="+", required=True, help="the kept states of the schools")
    t.add_argument("--school-cache", nargs="+", required=True, help="what the readings give at their answers (collect)")
    t.add_argument("--dev", required=True, help="the kept states of the text an epoch is chosen by")
    t.add_argument("--dev-cache", required=True)
    t.add_argument("--gold", required=True, help="the answers people gave (gold175.py)")
    t.add_argument("--out", required=True)
    t.add_argument("--attend", type=int, default=0, help="compare every word with so many words of the question")
    t.add_argument("--hidden", type=int, default=128)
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
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    return dict(collect=collect, teach=teach, read=read)[args.what](args)


if __name__ == "__main__":
    main()
