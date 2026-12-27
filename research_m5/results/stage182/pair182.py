"""Stage 182: a reader over a question and pages of a library that was read once.  The cell has read the library
(lib182.py: every paragraph of SQuAD a page, no question under it) and, apart from it, the questions (apart8 of stage
181).  Nothing is read again: for a question and a page the reader of stage 177 that gets nothing of the two readings
goes over the last words of the page (its head counts) and then over the words of the question -- at most 256 words,
the same row a question alone under its page gives -- with the states of the cell the two texts keep, the numbers of
the search (point146.search, counted for the pair) and a look at the words of the question.

A question comes with the pages a search found for it, not with its own.  The marks of the runs are not made into
probabilities on a page: the runs of all the pages of a question and "no answer" share one probability (Clark and
Gardner, 2018), so the reader also says which page it answers from, and that none holds the answer.  It is taught on
the questions of the schools with the first --many pages found for each among the pages of the training set: the runs
whose text is the answer share the probability; where no page holds one, "no answer" gets it.

    python pair182.py teach --lib L1 [L2 ...] --pages lib-pages.jsonl --found found.jsonl --apart Q
                            --apart-probes apart-probes.jsonl --counts C --gold gold.json --out PAIR.pt
                            [--many 3] [--attend 24] [--epochs 5] [--share 1.0] [--seed N] [--device auto]
    python pair182.py read --pair PAIR.pt --lib ... --pages ... --found ... --apart Q --apart-probes ...
                           --counts C --out ANSWERS.jsonl [--part dev] [--many 1 3 5 10]

read gives, for every question of the test, the answer from its own page alone (own) and from the first 1, 3, ...
pages found.
"""
import argparse
import json
import math
import os
import sys
import time
import types

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage181"))
import span181 as A  # noqa: E402  (it puts span177 and the stages of the pointer on the path)

K = A.K
S, P, CANDS, LN2, log = K.S, K.P, K.CANDS, K.LN2, K.log
INF = float("inf")


class Library:
    """The kept states of the texts of the library and where every page stands.  The words of all the texts are
    numbered in one row; a page is the words first..end-1: the words of its head and of its paragraph."""

    def __init__(self, folders, pages, counts, tables):
        with open(pages) as fh:
            rows = [json.loads(l) for l in fh]
        assert [r["page"] for r in rows] == list(range(len(rows))), "the pages are not in their order"
        assert max(r["text"] for r in rows) == len(folders), "a folder of kept states for every text of the library"
        self.pages = len(rows)
        self.first = np.zeros(len(rows), dtype=np.int64)
        self.end = np.zeros(len(rows), dtype=np.int64)
        self.stop = np.zeros(len(rows), dtype=np.int64)  # the byte after the paragraph, in its text
        self.text = np.array([r["text"] - 1 for r in rows], dtype=np.int64)
        self.x, self.starts, self.ends, self.tables, off = [], [], [], [], [0]
        ids, pids, rare, before, after, tex = [], [], [], [], [], []
        for k, folder in enumerate(folders):
            points = S.states144.load(folder)
            words = P.Words(points, counts)
            starts = points.at[points.words]
            mine = np.flatnonzero(self.text == k)
            at = np.array([rows[i]["at"] for i in mine], dtype=np.int64)
            stop = at + np.array([rows[i]["length"] for i in mine], dtype=np.int64)
            pt = np.searchsorted(points.at, at)
            assert (points.at[np.minimum(pt, len(points.at) - 1)] == at).all(), "a paragraph does not begin at a point"
            self.first[mine] = off[-1] + points.page_first[pt]
            self.end[mine] = off[-1] + np.searchsorted(starts, stop, side="left")
            self.stop[mine] = stop
            ids.append(words.id)
            pids.append(words.pid)
            rare.append(words.rare)
            before.append(points.q_row[points.words])
            after.append(points.end_row)
            tex.append(np.full(len(points.words), k, dtype=np.int64))
            self.x.append(np.asarray(points.x).tobytes())
            self.starts.append(starts)
            self.ends.append(points.ends)
            self.tables.append(torch.from_numpy(np.ascontiguousarray(points.table)).to(tables))
            off.append(off[-1] + len(points.words))
        assert (self.end > self.first).all(), "a page with no words"
        self.off = np.array(off, dtype=np.int64)
        self.id, self.pid, self.rare = np.concatenate(ids), np.concatenate(pids), np.concatenate(rare)
        put = lambda a: torch.from_numpy(np.concatenate(a).astype(np.int64)).to(tables)
        self.before, self.after, self.tex = put(before), put(after), put(tex)
        self.state = self.tables[0].shape[1]

    def states(self, w, device):
        """The states of the cell before and after the words w (their numbers in the row, on the device of the
        tables): [len(w), 2 * state] on the device."""
        out = torch.zeros((len(w), 2 * self.state), device=device)
        tex = self.tex[w]
        for k, table in enumerate(self.tables):
            m = tex == k
            if m.any():
                u = w[m]
                out[m.to(device)] = torch.cat([table[self.before[u]], table[self.after[u]]], -1).to(device).float()
        return out

    def local(self, w):
        k = int(np.searchsorted(self.off, w, side="right")) - 1
        return k, int(w - self.off[k])

    def said(self, w0, w1):
        """The text of the words w0..w1 (their numbers in the row), as it was before text145.escape."""
        k, i = self.local(w0)
        return S.plain(self.x[k][self.starts[k][i]:self.ends[k][i + w1 - w0]])

    def runs(self, page, f, answer, longest):
        """The runs of the words f..end-1 of a page whose text is the answer (bytes, as it is written): pairs (the
        first word, how many words more), the first word counted from f."""
        k, i = self.local(f)
        last = int(self.end[page] - self.off[k])
        got = S.runs_of(types.SimpleNamespace(ends=self.ends[k]), self.starts[k], self.x[k], int(self.starts[k][i]),
                        int(self.stop[page]), answer, i, last, longest)
        return [(a - i, b - a) for a, b in got]


class Pairs:
    """What the reader gets for pairs of a question and a page."""

    def __init__(self, lib, questions, counts, attend, device, tables):
        self.lib, self.attend, self.device, self.tables = lib, attend, device, tables
        w = P.Words(questions.points, counts)
        self.qid, self.qpid, self.qrare = w.id, w.pid, w.rare
        self.qbefore, self.qafter, self.qtable = questions.on(device, tables)
        self.qlast = questions.last

    def shape(self, qf, ql, pages):
        """For the pairs (the words qf..ql-1 of the text of questions, a page): the first word of the page that is
        read, how many words of the page are read, how many words in all."""
        nq = ql - qf
        f = np.maximum(self.lib.first[pages], self.lib.end[pages] - (CANDS - nq))
        npage = self.lib.end[pages] - f
        return f, npage, npage + nq

    def search(self, qf, ql, pages):
        """point146.search for the pairs: [A, CANDS, nf], the candidate c is the word c + 1 words back from the end
        of the question.  The search is run over a made-up row of words that holds, for every pair, the words it
        looks back at: the last words of the page, then the words of the question."""
        nq = ql - qf
        back = self.lib.end[pages] - np.maximum(self.lib.first[pages], self.lib.end[pages] - (P.GO - nq))
        length = back + nq
        stop = np.cumsum(length)
        start = stop - length
        pair = np.repeat(np.arange(len(pages)), length)
        pos = np.arange(int(stop[-1])) - start[pair]
        inpage = pos < back[pair]
        wp = np.clip((self.lib.end[pages] - back)[pair] + pos, 0, len(self.lib.id) - 1)
        wq = np.clip(qf[pair] + pos - back[pair], 0, len(self.qid) - 1)
        words = types.SimpleNamespace(line=stop - nq, id=np.where(inpage, self.lib.id[wp], self.qid[wq]),
                                      pid=np.where(inpage, self.lib.pid[wp], self.qpid[wq]),
                                      rare=np.where(inpage, self.lib.rare[wp], self.qrare[wq]).astype(np.float32))
        return P.search(types.SimpleNamespace(before=stop, page_first=start), words, np.arange(len(pages)),
                        prefix=True, relative=True)

    def batch(self, qf, ql, pages):
        """What the reader gets for the pairs (arrays of one length): the states [A, N, 2 * state], the numbers of
        the search [A, N, nf], how many words each row holds [A], how many of them are of the page [A], the states
        after the first words of the question and which of them are there; and the first word of the page that is
        read (an array, the numbers in the row of the library)."""
        dev, put = self.device, lambda a, d: torch.from_numpy(np.ascontiguousarray(a)).to(d)
        f, npage, n = self.shape(qf, ql, pages)
        t = np.arange(int(n.max()))[None, :]
        inpage = t < npage[:, None]
        given = torch.zeros((len(pages), t.shape[1], 2 * self.lib.state), device=dev)
        b, i = np.nonzero(inpage)
        given[put(b, dev), put(i, dev)] = self.lib.states(put(f[b] + i, self.tables), dev)
        b, i = np.nonzero(~inpage & (t < n[:, None]))
        a = put(np.minimum(qf[b] + i - npage[b], self.qlast), self.tables)
        given[put(b, dev), put(i, dev)] = torch.cat(
            [self.qtable[self.qbefore[a]], self.qtable[self.qafter[a]]], -1).to(dev).float()
        c = np.clip(n[:, None] - 1 - t, 0, CANDS - 1)  # the candidate that is the word t of the row
        feats = put(np.take_along_axis(self.search(qf, ql, pages).numpy(), c[..., None], 1), dev)
        line, line_on = None, None
        if self.attend:
            lw = qf[:, None] + np.arange(self.attend)[None, :]
            line_on = put(lw < ql[:, None], dev)
            a = put(np.minimum(lw, self.qlast), self.tables)
            line = self.qtable[self.qafter[a]].to(dev).float() * line_on[..., None]
        return given, feats, put(n, dev), put(npage, dev), line, line_on, f


class Pair(K.Span):
    """The reader of stage 177 that gets nothing of the two readings, with a mark for "no answer"; a run is made
    of words of the page only, and its mark is not made into a probability on the page."""

    def __init__(self, nf, state, hidden=128, kd=64, qd=32, fd=16, attend=0, longest=16, layers=1, dim=128):
        super().__init__(dim, nf, state, hidden, kd, qd, fd, attend, longest, layers, blind=True)
        self.none = nn.Parameter(torch.zeros(()))
        self.shape = dict(nf=nf, state=state, hidden=hidden, kd=kd, qd=qd, fd=fd, attend=attend, longest=longest,
                          layers=layers, dim=dim)

    def marks(self, given, feats, n, npage, line=None, line_on=None):
        """span177.Span.forward up to the marks: [A, N, longest], the mark of the run that begins at the word i and
        holds d + 1 words; minus infinity where the run is not made of words of the page."""
        A_, N = given.shape[:2]
        dev = given.device
        t = torch.arange(N, device=dev)[None, :]
        on = t < n[:, None]
        k = torch.tanh(self.kp(given))
        asked = torch.zeros((A_, self.qp.in_features), device=dev)
        parts = [k, torch.tanh(self.qp(asked))[:, None, :].expand(-1, N, -1), torch.tanh(self.fp(feats)),
                 torch.zeros((A_, N, 2), device=dev)]
        if self.attend:
            l = torch.tanh(self.lp(line))
            sim = (k @ l.transpose(1, 2) / math.sqrt(self.kd)).masked_fill(~line_on[:, None, :], -1e9)
            has = line_on.any(1).float()[:, None, None]
            got = (torch.softmax(sim, -1) @ l) * has
            parts += [got, k * got, sim.max(-1, keepdim=True).values.clamp(min=-20.0) * has]
        x = torch.cat(parts, -1) * on[..., None]
        packed = pack_padded_sequence(x, n.cpu(), batch_first=True, enforce_sorted=False)
        h = pad_packed_sequence(self.gru(packed)[0], batch_first=True, total_length=N)[0]
        page = t < npage[:, None]
        s = self.start(h).squeeze(-1).masked_fill(~page, -INF)
        e = self.end(h).squeeze(-1).masked_fill(~page, -INF)
        e = torch.cat([e, torch.full((A_, self.longest - 1), -INF, device=dev)], 1)
        return s[:, :, None] + e.unfold(1, self.longest, 1)

    def share(self, runs, many):
        """The marks of the pairs [G * many, N, longest] -> the log-probabilities of the runs of all the pages of
        each of the G questions and, the last, of "no answer": [G, many * N * longest + 1]."""
        G = runs.shape[0] // many
        return F.log_softmax(torch.cat([runs.reshape(G, -1), self.none.expand(G, 1)], 1), -1)


def pair_of(path, device):
    k = torch.load(path, weights_only=True, map_location="cpu")
    pair = Pair(**k["shape"])
    pair.load_state_dict(k["model"])
    pair.eval()
    for p in pair.parameters():
        p.requires_grad_(False)
    return pair.to(device), k


def found_of(path, parts):
    with open(path) as fh:
        return [r for r in map(json.loads, fh) if r["part"] in parts]


@torch.no_grad()
def answers_of(pair, pairs, questions, rows, many, own=True, batch=16):
    """For the questions rows (of found.jsonl): what the reader says from the first k pages found, for every k of
    many, and from the page of the question alone ("own") -- dict(answer, logp: of its run, none: the
    log-probability of "no answer", page: which of the pages it stands on, the first found is 0)."""
    lib, top = pairs.lib, max(many)
    qf, ql = questions.words([r["uuid"] for r in rows])
    out = []
    for s in range(0, len(rows), batch):
        part = rows[s:s + batch]
        G, M = len(part), top + int(own)
        pages = np.array([r["found"][:top] + ([r["home"]] if own else []) for r in part], dtype=np.int64)
        assert pages.shape == (G, M), "fewer pages were found than are read"
        given, feats, n, npage, line, line_on, f = pairs.batch(np.repeat(qf[s:s + batch], M), np.repeat(ql[s:s + batch], M),
                                                               pages.reshape(-1))
        runs = pair.marks(given, feats, n, npage, line, line_on).reshape(G, M, -1)
        width = runs.shape[2]
        got = [dict() for _ in part]
        for name, lo, hi in [(str(k), 0, k) for k in many] + ([("own", top, top + 1)] if own else []):
            lp = pair.share(runs[:, lo:hi].reshape(G * (hi - lo), -1, pair.longest), hi - lo).cpu()
            best = lp[:, :-1].argmax(1).numpy()
            for g in range(G):
                slot, rest = divmod(int(best[g]), width)
                i, d = divmod(rest, pair.longest)
                w = int(f[g * M + lo + slot]) + i
                got[g][name] = dict(answer=lib.said(w, w + d), logp=float(lp[g, best[g]]), none=float(lp[g, -1]),
                                    page=slot)
        out += got
    return out


def marks_of(got, rows, gold, name):
    m = [S.scores_of(g[name]["answer"], gold[r["uuid"]]) for g, r in zip(got, rows)]
    return 100.0 * float(np.mean([a for a, _ in m])), 100.0 * float(np.mean([b for _, b in m]))


def load(args, parts):
    device, tables = K.devices_of(args)
    counts = P.counts_of(args.counts)
    lib = Library(args.lib, args.pages, counts, tables)
    questions = A.Questions(args.apart, args.apart_probes)
    return device, lib, questions, Pairs(lib, questions, counts, args.attend, device, tables), found_of(args.found, parts)


def teach(args):
    args.attend = args.look
    device, lib, questions, pairs, found = load(args, ("taught", "dev"))
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    with open(args.gold) as fh:
        gold = json.load(fh)
    school, dev = [r for r in found if r["part"] == "taught"], [r for r in found if r["part"] == "dev"]
    assert school and dev and all(r["uuid"] in gold for r in dev), "the questions of the schools and of the dev half"
    if args.share < 1.0:  # a trial
        school = [school[i] for i in sorted(rng.choice(len(school), max(int(args.share * len(school)), args.batch),
                                                       replace=False))]
    R, longest = args.many, args.longest
    qf, ql = questions.words([r["uuid"] for r in school])
    pg = np.array([r["found"][:R] for r in school], dtype=np.int64)
    assert pg.shape == (len(school), R), "fewer pages were found than are taught"
    first = pairs.shape(np.repeat(qf, R), np.repeat(ql, R), pg.reshape(-1))[0].reshape(len(school), R)
    tq, tr, ti, td = [], [], [], []  # the right runs: the question, which of its pages, the first word, the words more
    for q, r in enumerate(school):
        answer = r["obj"].encode()
        for k in range(R):
            for i, d in lib.runs(int(pg[q, k]), int(first[q, k]), answer, longest):
                tq.append(q)
                tr.append(k)
                ti.append(i)
                td.append(d)
    tq, tr, ti, td = (np.array(a, dtype=np.int64) for a in (tq, tr, ti, td))
    ptr = np.searchsorted(tq, np.arange(len(school) + 1))
    has = ptr[1:] > ptr[:-1]
    pair = Pair(pairs.search(qf[:1], ql[:1], pg[:1, 0]).shape[-1], lib.state, args.hidden, args.kd, args.qd, args.fd,
                args.look, longest, args.layers).to(device)
    home = np.array([r["home"] in r["found"][:R] for r in school])
    log("PAIR182 teach on %s (the states of the cell on %s): a reader of %d weights (both ways, %d units, %d layer%s, "
        "looks at %d words of the question; a run holds at most %d words of a page) on %d questions of the schools, "
        "each with the first %d pages found for it among %d pages of the library: the page of the question is among "
        "them for %.1f %%, a run that is the answer for %.1f %% (%d runs; the other questions teach \"no answer\"); "
        "the epoch is chosen by the %d questions of the dev half with their first %d pages found" % (
            device, pairs.tables, sum(p.numel() for p in pair.parameters()), args.hidden, args.layers,
            "" if args.layers == 1 else "s", args.look, longest, len(school), R, lib.pages, 100.0 * home.mean(),
            100.0 * has.mean(), len(tq), len(dev), R))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    opt = torch.optim.Adam(pair.parameters(), lr=args.lr)
    steps = len(school) // args.batch
    total, done, best, best_epoch = args.epochs * steps, 0, None, 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        pair.train()
        perm = rng.permutation(len(school))
        cost, seen, silent = torch.zeros((), device=device), 0, torch.zeros((), device=device)
        for step in range(steps):
            sel = np.sort(perm[step * args.batch:(step + 1) * args.batch])
            for group in opt.param_groups:
                group["lr"] = args.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * done / total)))
            given, feats, n, npage, line, line_on, _ = pairs.batch(np.repeat(qf[sel], R), np.repeat(ql[sel], R),
                                                                    pg[sel].reshape(-1))
            lp = pair.share(pair.marks(given, feats, n, npage, line, line_on), R)
            right = np.zeros((len(sel), R, given.shape[1], longest), dtype=bool)
            for g, q in enumerate(sel):
                a, b = ptr[q], ptr[q + 1]
                right[g, tr[a:b], ti[a:b], td[a:b]] = True
            right = np.concatenate([right.reshape(len(sel), -1), ~has[sel][:, None]], 1)
            loss = -torch.logsumexp(lp.masked_fill(~torch.from_numpy(right).to(device), -INF), -1)
            opt.zero_grad()
            loss.mean().backward()
            nn.utils.clip_grad_norm_(pair.parameters(), 1.0)
            opt.step()
            done += 1
            cost += loss.detach().sum()
            seen += len(sel)
        pair.eval()
        got = answers_of(pair, pairs, questions, dev, [R], own=False)
        em, f1 = marks_of(got, dev, gold, str(R))
        log("epoch %d taught (%.0f s): the right answer costs %.3f bits in the schools; the dev half, the first %d "
            "pages found: the exact match %.1f %%, F1 %.1f %% of %d answers; \"no answer\" gets more than a half at "
            "%.1f %%" % (epoch, time.time() - t0, cost.item() / LN2 / max(seen, 1), R, em, f1, len(dev),
                         100.0 * float(np.mean([g[str(R)]["none"] > math.log(0.5) for g in got]))))
        if best is None or (em, f1) > best:
            best, best_epoch = (em, f1), epoch
            model = {k: v.cpu() for k, v in pair.state_dict().items()}
            torch.save(dict(model=model, shape=pair.shape, epoch=epoch, dev=[em, f1], many=R), args.out + ".new")
            os.replace(args.out + ".new", args.out)
    log("PAIR182 teach done: kept epoch %d of %d (the exact match %.1f %%, F1 %.1f %% of the dev half): %s" % (
        best_epoch, args.epochs, best[0], best[1], args.out))


def read(args):
    pair, k = pair_of(args.pair, K.devices_of(args)[0])
    args.attend = pair.attend
    device, lib, questions, pairs, found = load(args, (args.part,) if args.part else ("dev", "test"))
    many = sorted(set(args.many))
    t0 = time.time()
    got = answers_of(pair, pairs, questions, found, many)
    took = time.time() - t0
    qf, ql = questions.words([r["uuid"] for r in found])
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out + ".new", "w") as fh:
        for q, (r, g) in enumerate(zip(found, got)):
            pages = np.array(r["found"][:max(many)] + [r["home"]], dtype=np.int64)
            f = pairs.shape(np.repeat(qf[q], len(pages)), np.repeat(ql[q], len(pages)), pages)[0]
            reach = [bool(lib.runs(int(p), int(a), r["obj"].encode(), pair.longest)) for p, a in zip(pages, f)]
            fh.write(json.dumps(dict(uuid=r["uuid"], part=r["part"],
                                     home=r["found"].index(r["home"]) if r["home"] in r["found"] else -1,
                                     reach=reach[:-1], reach_own=reach[-1], **g), ensure_ascii=False) + "\n")
    os.replace(args.out + ".new", args.out)
    log("PAIR182 %s reads %d questions (epoch %d): from its own page and from the first %s pages found; %.1f ms a "
        "question for %d pages in all (the search and the two texts are not counted): %s" % (
            os.path.basename(args.pair), len(found), k["epoch"], ", ".join(map(str, many)),
            1000.0 * took / max(len(found), 1), max(many) + 1, args.out))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    t = sub.add_parser("teach")
    t.add_argument("--gold", required=True, help="the answers people gave (gold175.py)")
    t.add_argument("--many", type=int, default=3, help="the pages found that a question is taught with")
    t.add_argument("--look", type=int, default=24, help="compare every word with so many words of the question")
    t.add_argument("--hidden", type=int, default=128)
    t.add_argument("--layers", type=int, default=1)
    t.add_argument("--kd", type=int, default=64)
    t.add_argument("--qd", type=int, default=32)
    t.add_argument("--fd", type=int, default=16)
    t.add_argument("--longest", type=int, default=16)
    t.add_argument("--epochs", type=int, default=5)
    t.add_argument("--batch", type=int, default=64, help="questions a step")
    t.add_argument("--share", type=float, default=1.0, help="a trial: only this share of the questions of the schools")
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--seed", type=int, default=0)
    r = sub.add_parser("read")
    r.add_argument("--pair", required=True)
    r.add_argument("--part", help="only the questions of this half (a trial: dev)")
    r.add_argument("--many", type=int, nargs="+", default=[1, 3, 5, 10])
    for p, name in ((t, "PAIR.pt"), (r, "ANSWERS.jsonl")):
        p.add_argument("--lib", nargs="+", required=True, help="the kept states of the texts of the library, in order")
        p.add_argument("--pages", required=True, help="lib-pages.jsonl of lib182.py")
        p.add_argument("--found", required=True, help="found.jsonl of lib182.py")
        p.add_argument("--apart", required=True, help="the kept states of the text where the questions stand apart")
        p.add_argument("--apart-probes", required=True, help="where every question stands in it (text181.py)")
        p.add_argument("--counts", required=True)
        p.add_argument("--out", required=True, help=name)
        p.add_argument("--device", default="auto", help="auto: the card if there is one")
        p.add_argument("--tables", default="same", choices=("same", "cpu"),
                       help="cpu: the states of the cell stay in the memory of the machine")
    args = ap.parse_args()
    dict(teach=teach, read=read)[args.what](args)


if __name__ == "__main__":
    main()
