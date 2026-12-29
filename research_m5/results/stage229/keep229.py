"""Stage 229: a skill kept as a memory of examples -- nothing is taught, no weight of the reader changes.

Stage 224: words (the reader of the device with no net) taught further 64 steps on the first 256 answers of a set
is a file of skill.  Here the reader reads the pages of the same 256 examples as it is, and the memory keeps of
every example

    what the reader holds of some runs of words of the page -- the state of its GRU at the first word of the run and
    at the last one (512 numbers, made of length one) -- with a mark: this run is the answer, or it is one of the
    first runs the reader liked that are not;
    what the words of the question say (the middle of the states no net gives them) and what the words of the
    answer say (the same middle).

For a new question the reader gives every run a share as before; its first TOP runs are weighed again:

    the logarithm of the share
      + LAM * (the part of right runs among the NEAR nearest runs of the memory, by what the reader holds of them)
      + MU * (how like the run is to the answers of the ASK nearest questions of the memory, by what the words say)

NEAR, LAM and MU are chosen on the memory itself: every example is answered with the memory of the examples of the
other pages (examples whose pages share twelve words in a row are examples of one page: a new question never finds
its own page in the memory).  A memory that does not help itself is not used: LAM and MU are 0.

    python keep229.py remember --span WORDS.pt --counts C --states S --cache C.npz --name KIND --out MEM.npz
                               [--take 256] [--part taught] [--cond re]
    python keep229.py choose --mem MEM.npz ... --out LAW.json
    python keep229.py read --span WORDS.pt --counts C --states S --cache C.npz --mem MEM.npz ... --law LAW.json
                           --out ANSWERS.jsonl [--part dev]
    python -I -B keep229.py decide --questions Q.npz --pages pages.npz --law-route law.json --part dev|test
                           --answers DIR --few DIR --all DIR --gold-news gold-3.json [--trial]

The answers of a memory NAME to the questions of a text TEXT are DIR/NAME.TEXT.jsonl: mem-KIND (the memory of 256
examples of a kind), m64-KIND and m1024-KIND (other sizes, the text of the kind only), pool (one memory of the five
kinds).  The answers hold three strings: answer (the memory: the rules), line (the runs of the memory folded into one line
of 512 numbers by least squares, for reading), plain (the reader as it is: it must be the answer of words).
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.environ.get("MX_RESULTS") or os.path.join(HERE, "..")

TOP = 64                       # the first runs of a question that are weighed again
WRONG = 8                      # the first wrong runs of an example the memory keeps as wrong
ASK = 4                        # the nearest questions of the memory whose answers a run is likened to
SHINGLE = 12                   # examples whose pages share so many words in a row are examples of one page
OPEN = b'<text xml:space="preserve">'  # the head of a page of the texts ends with it (text162.py)
NEARS = (4, 8, 16, 32)
LAMS = (0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)
MUS = (0.0, 4.0, 8.0, 16.0, 32.0, 64.0)
ALPHAS = (1.0, 10.0, 100.0)    # the line: the weight of the square of its numbers
FOLDS = 8                      # the line is chosen on eight parts of the pages, each read by the line of the rest
REPLACES, NOT_REPLACES = 0.75, 0.25   # P: the share of what the file of the same examples gives
NOT_WORSE = 1.5                # D: the device with memories against the device with files, the six sets
HOLDS = 2.0                    # R: the home of the device with memories
HARM = 1.5                     # U: the kinds with no example
SIZES = (64, 1024)             # two more sizes of a memory, for reading (the set of the kind only)
BLOCK = 8192                   # the runs likened to the memory at once
TEXTS = ("alone", "o1", "o2", "o3")


def reader():
    """The programs of the reader (they bring torch); not needed for the decision."""
    global torch, B, S, P, pad_packed_sequence
    import torch
    from torch.nn.utils.rnn import pad_packed_sequence
    sys.path.insert(0, os.path.join(R, "stage177"))
    import span177 as B
    S, P = B.S, B.P


def length_one(v):
    return v / v.norm(dim=-1, keepdim=True).clamp(min=1e-6)


def inside(span, kept, sel):
    """Of the questions SEL: the shares the reader gives the runs, its state at every word of the page, what no net
    says of every word of the page (the state after the word), what the words of the question say (their middle)."""
    got = {}
    hook = span.gru.register_forward_hook(lambda module, inputs, output: got.update(h=output[0]))
    batch = kept.batch(torch.from_numpy(sel).to(kept.device))
    try:
        lp = span(*batch)
    finally:
        hook.remove()
    h = pad_packed_sequence(got["h"], batch_first=True, total_length=lp.shape[1])[0]
    given, line, line_on = batch[0], batch[6], batch[7]
    asked = length_one((line * line_on[..., None]).sum(1))
    return lp.cpu(), h.cpu(), given[..., given.shape[-1] // 2:].cpu(), asked.cpu()


def first_runs(lp, top):
    """The TOP runs of one question by the reader: the first word, the length less one, the logarithm of the share."""
    flat = lp.reshape(-1)
    val, idx = flat.topk(min(top, flat.shape[0]))
    ok = torch.isfinite(val)
    val, idx = val[ok], idx[ok]
    return idx // lp.shape[1], idx % lp.shape[1], val


def held(h, i, d):
    """What the reader holds of the runs: its state at the first word and at the last one, of length one."""
    return length_one(torch.cat([h[i], h[i + d]], -1))


def told(word, i, d):
    """What the words of the runs say: the middle of what no net says of each, of length one."""
    c = torch.cat([torch.zeros(1, word.shape[1]), word.cumsum(0)])
    return length_one((c[i + d + 1] - c[i]) / (d + 1)[:, None].float())


def pages_of(text, rows):
    """A number for every example: the examples whose pages share SHINGLE words in a row get one number.  The page
    is what stands between the head of the page (it ends with OPEN) and the blank line before the question."""
    points, cache, _, starts = text
    x, parent, seen = np.asarray(points.x), list(range(len(rows))), {}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for e, r in enumerate(rows):
        f, n = int(cache["nw"][r] - cache["n"][r]), int(cache["n"][r])
        span = x[starts[f]:points.ends[f + n - 1]].tobytes()
        span = span[span.rfind(OPEN) + len(OPEN) if OPEN in span else 0:]
        words = (span[:span.rfind(b"\n\n")] if b"\n\n" in span else span).split()
        for w in range(len(words) - SHINGLE + 1):
            a, b = find(e), find(seen.setdefault(b" ".join(words[w:w + SHINGLE]), e))
            if a != b:
                parent[max(a, b)] = min(a, b)
    return np.array([find(e) for e in range(len(rows))], dtype=np.int32)


def opened(args):
    device = torch.device("cpu")
    span, k = B.span_of(args.span, device)
    text = S.text_of(args.states, args.cache, P.counts_of(args.counts))
    assert int(text[1]["longest"]) == span.longest, "the readings were kept for runs of another length"
    assert span.attend, "the reader does not look at the words of the question"
    return span, k, text, B.Kept(text, span.attend, device, device)


def remember(args):
    reader()
    span, k, text, kept = opened(args)
    cache = text[1]
    rows = np.unique(cache["tb"])  # the answers that are runs among the candidates, as the school of stage 210 takes
    if args.part:
        rows = rows[cache["part"][rows] == args.part]
    if args.cond:
        rows = rows[cache["cond"][rows] == args.cond]
    rows = rows[:args.take]
    assert len(rows), "no example"
    marks = {int(r): set() for r in rows}
    for b, i, j in zip(cache["tb"], cache["ti"], cache["tj"]):
        if int(b) in marks:
            marks[int(b)].add((int(i), int(j - i)))
    rep, said, lps, right, ex, rank, keep, first, asks, firsts = [], [], [], [], [], [], [], [], [], 0
    with torch.no_grad():
        for s in range(0, len(rows), args.batch):
            sel = rows[s:s + args.batch]
            lp, h, word, asked = inside(span, kept, sel)
            asks.append(asked.numpy().astype(np.float16))
            for b, r in enumerate(sel):
                i, d, val = first_runs(lp[b], TOP)
                runs = list(zip(i.tolist(), d.tolist()))
                good = [run in marks[int(r)] for run in runs]
                firsts += int(good[0])
                more = [run for run in sorted(marks[int(r)])
                        if run not in runs and np.isfinite(float(lp[b, run[0], run[1]]))]
                if more:  # a right run the reader does not hold among its first ones
                    i = torch.cat([i, torch.tensor([run[0] for run in more])])
                    d = torch.cat([d, torch.tensor([run[1] for run in more])])
                    val = torch.cat([val, torch.stack([lp[b, run[0], run[1]] for run in more])])
                good = np.array(good + [True] * len(more))
                wrong = np.cumsum(~good)  # the place of a wrong run among the wrong ones
                one = np.zeros(len(good), dtype=bool)  # the right run of the greatest share stands for the answer
                at = np.flatnonzero(good)
                one[at[int(np.argmax(val.numpy()[at]))]] = True
                rep.append(held(h[b], i, d).numpy().astype(np.float16))
                said.append(told(word[b], i, d).numpy().astype(np.float16))
                lps.append(val.numpy().astype(np.float32))
                right.append(good)
                rank.append(np.concatenate([np.arange(len(runs)), -np.ones(len(more))]).astype(np.int16))
                keep.append(good | (wrong <= WRONG))
                first.append(one)
                ex.append(np.full(len(good), s + b, dtype=np.int32))
    page = pages_of(text, rows)
    out = dict(rep=np.concatenate(rep), said=np.concatenate(said), lp=np.concatenate(lps), page=page,
               right=np.concatenate(right), rank=np.concatenate(rank), keep=np.concatenate(keep),
               first=np.concatenate(first), ex=np.concatenate(ex), asked=np.concatenate(asks),
               uuid=np.array([str(cache["uuid"][r]) for r in rows]), name=np.array(args.name),
               span=np.array(os.path.basename(args.span)), examples=np.array(len(rows)))
    assert int(out["first"].sum()) == len(rows) and len(out["asked"]) == len(rows)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(args.out + ".new.npz", **out)
    os.replace(args.out + ".new.npz", args.out)
    B.log("KEEP229 remember %s: %d examples of %s (the first answers that are runs among the candidates), read by %s "
          "(epoch %d) as it is, on %d different pages; the memory keeps %d runs (%d right, %d wrong -- the first %d wrong ones the reader "
          "liked at every example) of the %d weighed, and a question and an answer an example; the reader's first "
          "run is right at %.1f %% of the examples; a file of %d bytes: %s" % (
              args.name, len(rows), os.path.basename(args.states.rstrip("/")), os.path.basename(args.span),
              k["epoch"], len(np.unique(page)), int(out["keep"].sum()), int((out["keep"] & out["right"]).sum()),
              int((out["keep"] & ~out["right"]).sum()), WRONG, len(out["ex"]), 100.0 * firsts / len(rows),
              os.path.getsize(args.out), args.out))


def memory_of(paths):
    """The memories as one: the runs with the number of their example, counted through the memories."""
    parts, base, names, asked, pages = [], 0, [], [], []
    for path in paths:
        m = np.load(path)
        pages.append(m["page"].astype(np.int64) + base)
        parts.append(dict(rep=m["rep"].astype(np.float32), said=m["said"].astype(np.float32), lp=m["lp"],
                          right=m["right"], rank=m["rank"], keep=m["keep"], first=m["first"], ex=m["ex"] + base,
                          kind=np.full(len(m["ex"]), len(names))))
        asked.append(m["asked"].astype(np.float32))
        base += int(m["examples"])
        names.append(str(m["name"]))
    m = {f: np.concatenate([p[f] for p in parts]) for f in parts[0]}
    m["asked"] = np.concatenate(asked)
    m["page"] = np.concatenate(pages)  # the page of every example
    answer = np.zeros((base, m["said"].shape[1]), dtype=np.float32)
    answer[m["ex"][m["first"]]] = m["said"][m["first"]]
    m["answer"] = answer  # what the words of the answer of every example say
    return m, names, base


def votes(sims, y, nears):
    """For every row of likenesses: the part of right runs among its NEAR nearest runs of the memory."""
    top = min(max(nears), sims.shape[1])
    part = np.argpartition(-sims, top - 1, axis=1)[:, :top]
    order = np.take_along_axis(part, np.argsort(-np.take_along_axis(sims, part, 1), axis=1), 1)
    got = np.cumsum(y[order], axis=1)
    return {k: got[:, min(k, top) - 1] / min(k, top) for k in nears}


def line_of(x, y, alpha):
    """Least squares: one line of numbers that says from what the reader holds of a run whether it is right."""
    mean, base = x.mean(0), float(y.mean())
    z = (x - mean).astype(np.float64)
    w = np.linalg.solve(z.T @ z + alpha * np.eye(z.shape[1]), z.T @ (y - base))
    return mean, w.astype(np.float32), base


def firsts_of(ex, right, score):
    """Is the run of the greatest score right, for every example (ex is sorted)."""
    edges = np.flatnonzero(np.diff(ex)) + 1
    starts = np.concatenate([[0], edges])
    best = np.array([s + int(np.argmax(score[s:e])) for s, e in zip(starts, np.concatenate([edges, [len(ex)]]))])
    return ex[starts], right[best]


def choose(args):
    m, names, examples = memory_of(args.mem)
    can, keep = m["rank"] >= 0, m["keep"]
    ex, right, lp = m["ex"][can], m["right"][can], m["lp"][can]
    assert (np.diff(ex) >= 0).all()
    y = m["right"][keep].astype(np.float32)
    page = m["page"]
    rows, store, store_page = m["rep"][can], m["rep"][keep], page[m["ex"][keep]]
    vote = {near: np.zeros(len(ex), dtype=np.float32) for near in NEARS}
    for s in range(0, len(ex), BLOCK):
        sims = rows[s:s + BLOCK] @ store.T
        sims[page[ex[s:s + BLOCK]][:, None] == store_page[None, :]] = -np.inf  # answered by the other pages
        for near, got in votes(sims, y, NEARS).items():
            vote[near][s:s + BLOCK] = got
    near_q = m["asked"] @ m["asked"].T
    near_q[page[:, None] == page[None, :]] = -np.inf
    nb = np.argsort(-near_q, axis=1)[:, :ASK]  # the nearest questions of every example, its own page left out
    like = (m["said"][can] * m["answer"][nb].mean(1)[ex]).sum(1)
    kind_of = np.zeros(examples, dtype=np.int64)
    kind_of[m["ex"]] = m["kind"]
    table = np.zeros((len(NEARS), len(LAMS), len(MUS)))
    by_kind = {}
    for a, near in enumerate(NEARS):
        for b, lam in enumerate(LAMS):
            for c, mu in enumerate(MUS):
                who, got = firsts_of(ex, right, lp + lam * vote[near] + mu * like)
                table[a, b, c] = 100.0 * got.mean()
                by_kind[a, b, c] = [100.0 * got[kind_of[who] == kd].mean() for kd in range(len(names))]
    # the choice: the cell whose neighbourhood is the best (a cell and the cells next to it in the three grids), so
    # that one lucky cell among 192 is not taken; of equal ones the smaller weights
    smooth = np.zeros_like(table)
    for a in range(len(NEARS)):
        for b in range(len(LAMS)):
            for c in range(len(MUS)):
                smooth[a, b, c] = table[max(a - 1, 0):a + 2, max(b - 1, 0):b + 2, max(c - 1, 0):c + 2].mean()
    cells = [(a, b, c) for a in range(len(NEARS)) for b in range(len(LAMS)) for c in range(len(MUS))]
    best = max((x for x in cells if x[1] or x[2]), key=lambda x: (round(float(smooth[x]), 6), -x[1] - x[2], x[0]))
    plain = float(table[0, 0, 0])
    used = bool(table[best] > plain)
    if not used:  # a memory that does not help itself is not used
        best = (best[0], 0, 0)
    print("KEEP229 choose: the memory of %s: %d examples on %d pages, %d runs kept (%d right); every example is "
          "answered with the memory of the other pages, the reader's first %d runs weighed again" % (
              " + ".join(names), examples, len(np.unique(page)), int(keep.sum()), int(y.sum()), TOP))
    print("  the right answer first, %% of the examples, with NEAR %d (the reader as it is: %.1f):" % (
        NEARS[best[0]], plain))
    print("    %-10s %s" % ("", "  ".join("MU %-5g" % mu for mu in MUS)))
    for b, lam in enumerate(LAMS):
        print("    LAM %-6g %s" % (lam, "  ".join("%8.1f" % table[best[0], b, c] for c in range(len(MUS)))))
    runs_alone = max((x for x in cells if x[2] == 0), key=lambda x: (table[x], -x[1]))
    like_alone = max((x for x in cells if x[1] == 0), key=lambda x: (table[x], -x[2]))
    print("  the greatest cell of all: %.1f; with the runs alone (MU 0): %.1f (NEAR %d, LAM %g); with the answers "
          "alone (LAM 0): %.1f (MU %g)" % (
              table.max(), table[runs_alone], NEARS[runs_alone[0]], LAMS[runs_alone[1]], table[like_alone],
              MUS[like_alone[2]]))
    print("  chosen by the neighbourhood: NEAR %d, LAM %g, MU %g: %.1f %% (its neighbourhood %.1f) against %.1f %% of "
          "the reader as it is%s%s" % (
              NEARS[best[0]], LAMS[best[1]], MUS[best[2]], table[best], smooth[best], plain,
              "" if used else " -- the memory does not help itself and is not used",
              "; by the memory: " + ", ".join("%s %.1f -> %.1f" % (n, by_kind[0, 0, 0][i], by_kind[best][i])
                                               for i, n in enumerate(names)) if len(names) > 1 else ""))
    # the line, for reading: eight parts of the examples, each read by the line of the others
    fold = page[m["ex"]] % FOLDS
    lines = {}
    for alpha in ALPHAS:
        pred = np.zeros(int(can.sum()), dtype=np.float32)
        for f in range(FOLDS):
            fit = keep & (fold != f)
            mean, w, base = line_of(m["rep"][fit], m["right"][fit].astype(np.float64), alpha)
            here = fold[can] == f
            pred[here] = (m["rep"][can][here] - mean) @ w + base
        for lam in LAMS:
            lines[alpha, lam] = 100.0 * firsts_of(ex, right, lp + lam * pred)[1].mean()
    lbest = max(lines, key=lambda x: (round(lines[x], 6), -x[1], x[0]))
    print("  the line (for reading), the right answer first, % of the examples:")
    print("    %-10s %s" % ("", "  ".join("LAM %-4g" % lam for lam in LAMS)))
    for alpha in ALPHAS:
        print("    ALPHA %-4g %s" % (alpha, "  ".join("%8.1f" % lines[alpha, lam] for lam in LAMS)))
    print("  chosen: ALPHA %g, LAM %g: %.1f %%" % (lbest[0], lbest[1], lines[lbest]))
    law = dict(near=int(NEARS[best[0]]), lam=float(LAMS[best[1]]), mu=float(MUS[best[2]]), loo=float(table[best]),
               used=used, pages=int(len(np.unique(page))),
               around=float(smooth[best]), plain=plain, greatest=float(table.max()),
               runs_alone=float(table[runs_alone]), answers_alone=float(table[like_alone]),
               alpha=float(lbest[0]), line_lam=float(lbest[1]), line_loo=lines[lbest], names=names,
               examples=examples, top=TOP, wrong=WRONG, ask=ASK)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out + ".new", "w") as fh:
        json.dump(law, fh, indent=1)
    os.replace(args.out + ".new", args.out)


def read(args):
    reader()
    span, k, text, kept = opened(args)
    points, cache, _, starts = text
    with open(args.law) as fh:
        law = json.load(fh)
    m, names, examples = memory_of(args.mem)
    assert names == law["names"] and examples == law["examples"], "the law was chosen on another memory"
    keep = m["keep"]
    store, answer, asks = m["rep"][keep], m["answer"], m["asked"]
    y = m["right"][keep].astype(np.float32)
    mean, w, base = line_of(m["rep"][keep], m["right"][keep].astype(np.float64), law["alpha"])
    rows = np.flatnonzero(cache["part"] == args.part) if args.part else np.arange(len(cache["n"]))
    x, out = np.asarray(points.x), {}
    with torch.no_grad():
        for s in range(0, len(rows), args.batch):
            sel = np.sort(rows[s:s + args.batch])
            sel = sel[cache["n"][sel] > 0]
            if not len(sel):
                continue
            lp, h, word, asked = inside(span, kept, sel)
            nb = np.argsort(-(asked.numpy() @ asks.T), axis=1)[:, :law["ask"]]
            for b, r in enumerate(sel):
                i, d, val = first_runs(lp[b], TOP)
                rep, val = held(h[b], i, d).numpy(), val.numpy()
                vote = votes(rep @ store.T, y, (law["near"],))[law["near"]]
                like = told(word[b], i, d).numpy() @ answer[nb[b]].mean(0)
                near = int(np.argmax(val + law["lam"] * vote + law["mu"] * like))
                line = int(np.argmax(val + law["line_lam"] * ((rep - mean) @ w + base)))
                f = int(cache["nw"][r] - cache["n"][r])
                said = [S.plain(x[starts[f + int(i[c])]:points.ends[f + int(i[c]) + int(d[c])]])
                        for c in (near, line, 0)]
                out[int(r)] = (said, float(val[near]), int(i[near]), int(i[near] + d[near]), near, line)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    moved = lined = 0
    with open(args.out + ".new", "w") as fh:
        for r in rows:
            said, lp, i, j, near, line = out.get(int(r), (("", "", ""), float("-inf"), -1, -1, 0, 0))
            moved, lined = moved + int(near != 0), lined + int(line != 0)
            fh.write(json.dumps(dict(
                uuid=str(cache["uuid"][r]), cond=str(cache["cond"][r]), part=str(cache["part"][r]), answer=said[0],
                logp=lp, first=i, last=j, line=said[1], plain=said[2], place=near, line_place=line)) + "\n")
    os.replace(args.out + ".new", args.out)
    B.log("KEEP229 %s with the memory of %s (%d examples, %d runs; NEAR %d, LAM %g, MU %g) reads %s: %d answers "
          "given (epoch %d); the memory takes another run than the reader's first at %.1f %% of the questions, the "
          "line (ALPHA %g, LAM %g) at %.1f %%: %s" % (
              os.path.basename(args.span), " + ".join(names), examples, int(keep.sum()), law["near"], law["lam"],
              law["mu"], os.path.basename(args.states.rstrip("/")), len(rows), k["epoch"],
              100.0 * moved / max(len(rows), 1), law["alpha"], law["line_lam"], 100.0 * lined / max(len(rows), 1),
              args.out))


def decide(args):
    sys.path.insert(0, os.path.join(R, "stage224"))
    import few224 as F  # (it puts stage 222 on the path, and that one stages 218, 217, 188)
    P = F.P
    V = P.V
    pct, rows, scores_of = P.pct, P.rows, P.scores_of
    KINDS, SETS, READER, NAME, OWN, NONE, SIX = P.KINDS, P.SETS, P.READER, P.NAME, P.OWN, P.NONE, P.SIX
    FEW = F.FEW
    few = F.Few(args.questions, args.pages, FEW)
    weight, part = P.weight_of(args.law_route), args.part
    assert READER[KINDS[0]] == "words" and set(KINDS[1:]) == set(OWN)
    print("Stage 229: a skill kept as a memory of examples -- words (the reader of the device with no net) reads the "
          "first %d examples of a set as it is; the memory keeps what the reader holds of the right run and of its "
          "first %d wrong runs at every example, and what the words of the question and of the answer say; a new "
          "question is answered by the reader's share, the nearest runs of the memory and the answers of the nearest "
          "questions; nothing is taught.  Next to it words alone, words taught further on the same %d answers "
          "(stage 224), words and the whole school (stage 218)" % (FEW, WRONG, FEW))

    def said_of(folder, names, field="answer"):
        said = {w: {} for w in names}
        for w in names:
            for t in TEXTS:
                path = os.path.join(folder, "%s.%s.jsonl" % (w, t))
                if os.path.exists(path):
                    for a in rows(path):
                        said[w][a["uuid"]] = a[field]
        return said

    none = [READER[k] for k in KINDS]
    mems = ["mem-%s" % k for k in OWN]
    sizes = ["m%d-%s" % (n, k) for n in SIZES for k in OWN]
    said = dict(nall=said_of(args.all, none), nfew=said_of(args.few, none), mem=said_of(args.answers, mems),
                line=said_of(args.answers, mems, "line"), size=said_of(args.answers, sizes),
                pool=said_of(args.answers, ["pool"]), pline=said_of(args.answers, ["pool"], "line"),
                plain=said_of(args.answers, ["pool"], "plain"))
    idx = {c: few.at(c, part) for c in SETS}
    if args.trial:  # only the questions every memory of this stage has answered
        have = set.intersection(*(set(said[f][w]) for f, ws in (("mem", mems), ("pool", ["pool"])) for w in ws))
        idx = {c: np.array([i for i in idx[c] if str(few.uuid[i]) in have], dtype=np.int64) for c in SETS}
        print("  a trial: %s questions are answered by every memory" % ", ".join(
            "%s %d" % (c, len(idx[c])) for c in SETS))
    with open(os.path.join(R, "stage175/data/gold.json")) as fh:
        gold = json.load(fh)
    with open(os.path.join(R, "stage188/data/gold.json")) as fh:
        gold.update(json.load(fh))
    with open(args.gold_news) as fh:
        gold.update(json.load(fh))
    kept = {}

    def of(f, w, c, col=0):
        """The marks of the answers of W (of the family F) to the questions of the set C: exact match, or F1."""
        if (f, w, c) not in kept:
            kept[f, w, c] = np.array([scores_of(said[f][w][str(u)], gold[str(u)])
                                      for u in few.uuid[idx[c]]]).reshape(-1, 2)
        return kept[f, w, c][:, col]

    asked = [str(u) for c in SETS for u in few.uuid[idx[c]]]
    same = sum(said["plain"]["pool"][u] == said["nfew"]["words"][u] for u in asked)
    print("  the reader under the memory, as it is, gives the answer words gave in stage 224 at %d of %d questions"
          % (same, len(asked)))
    assert same >= 0.995 * len(asked), "the reader under the memory is not words"

    def mid(d, shorts):
        return float(np.mean([d[s] for s in shorts])) if len(shorts) else float("nan")

    em = {}
    for x in OWN:
        em[x] = dict(words=pct(of("nall", "words", x)), few=pct(of("nfew", x, x)), whole=pct(of("nall", x, x)),
                     mem=pct(of("mem", "mem-%s" % x, x)), line=pct(of("line", "mem-%s" % x, x)),
                     pool=pct(of("pool", "pool", x)), pline=pct(of("pline", "pool", x)),
                     f1_mem=pct(of("mem", "mem-%s" % x, x, 1)), f1_few=pct(of("nfew", x, x, 1)),
                     f1_words=pct(of("nall", "words", x, 1)))
        for n in SIZES:
            em[x]["m%d" % n] = pct(of("size", "m%d-%s" % (n, x), x))
    m = lambda w: mid({x: em[x][w] for x in OWN}, OWN)  # noqa: E731
    cols = ("words", "few", "whole", "mem", "line", "pool", "pline")
    print()
    print("  the %s parts, the exact match on the set X.  words alone; words taught further on %d answers of X (stage "
          "224); words and the whole school of X (stage 218); words with the memory of the same %d examples of X; "
          "the line of that memory; words with one memory of the %d examples of each of the five kinds, no kind "
          "told; its line" % (part, FEW, FEW, FEW))
    print("    %-22s %5s  %s" % ("", "", "  ".join("%10s" % w for w in (
        "words", "file 256", "whole", "memory", "its line", "one memory", "its line"))))
    for x in OWN:
        print("    %-22s %5d  %s" % (NAME[x] + ":", len(idx[x]), "  ".join("%10.1f" % em[x][w] for w in cols)))
    print("    %-22s %5s  %s" % ("the middle of the four:", "", "  ".join("%10.1f" % m(w) for w in cols)))
    rest = ("home",) + tuple(NONE)
    other = {c: dict(words=pct(of("nall", "words", c)), pool=pct(of("pool", "pool", c)),
                     pline=pct(of("pline", "pool", c))) for c in rest}
    for c in rest:
        print("    %-22s %5d  %10.1f  %10s  %10s  %10s  %10s  %10.1f  %10.1f" % (
            NAME[c] + ":", len(idx[c]), other[c]["words"], "", "", "", "", other[c]["pool"], other[c]["pline"]))
    # the device: the route of stage 224 gives every question to the home (words as it is) or to a memory of a kind
    pick = {c: few.route(idx[c], weight) for c in SETS}

    def routed(who, c):
        stack = np.stack([of(*who(k), c) for k in KINDS])
        return pct(stack[pick[c], np.arange(len(idx[c]))])

    files = {c: routed(lambda k: ("nfew", READER[k]), c) for c in SETS}
    device = {c: routed(lambda k: ("nfew", "words") if k == KINDS[0] else ("mem", "mem-%s" % k), c) for c in SETS}
    words = {c: pct(of("nall", "words", c)) for c in SETS}
    print()
    print("  the device under the route of stage 224 (the signatures of %d questions and their pages): with the four "
          "memories in the place of the four files" % FEW)
    print("    %-26s %10s  %10s  %10s" % ("", "words", "files", "memories"))
    for title, shorts in (("the home:", ("home",)), ("the four sets, the middle:", OWN),
                          ("DROP and BioASQ:", NONE), ("the six sets, the middle:", SIX)):
        print("    %-26s %10.1f  %10.1f  %10.1f" % (title, mid(words, shorts), mid(files, shorts),
                                                    mid(device, shorts)))
    print()
    print("  the memory by its size, the kind told (the set X after the first N examples of X; every size with its "
          "own NEAR, LAM and MU):")
    print("    %-22s %s" % ("", "  ".join("%10s" % w for w in ["words"] + ["%d" % n for n in SIZES[:1]] + [
        "%d" % FEW] + ["%d" % n for n in SIZES[1:]])))
    order = ["words"] + ["m%d" % n for n in SIZES[:1]] + ["mem"] + ["m%d" % n for n in SIZES[1:]]
    for x in OWN:
        print("    %-22s %s" % (NAME[x] + ":", "  ".join("%10.1f" % em[x][w] for w in order)))
    print("    %-22s %s" % ("the middle of the four:", "  ".join("%10.1f" % m(w) for w in order)))
    print()
    if part == "dev" or args.trial:
        print("  %s: no rule is read" % ("a trial" if args.trial else "the dev parts"))
        return
    g_file, g_mem = m("few") - m("words"), m("mem") - m("words")
    share = g_mem / g_file if g_file > 0 else float("nan")
    print("  P: the memory %s (the four sets in the middle, the kind told: the memory of %d examples gives %+.1f over "
          "words, the file taught on the same examples %+.1f: a share of %.2f; %s; %.2f and more -- replaces, %.2f "
          "and less -- does not)" % (
              "replaces the school" if share >= REPLACES else "does not replace the school" if share <= NOT_REPLACES
              else "replaces the school in part", FEW, g_mem, g_file, share,
              ", ".join("%s %+.1f against %+.1f" % (NAME[x], em[x]["mem"] - em[x]["words"],
                                                    em[x]["few"] - em[x]["words"]) for x in OWN),
              REPLACES, NOT_REPLACES))
    dd = mid(device, SIX) - mid(files, SIX)
    print("  D: the device with memories is %s the device with files (the six sets in the middle: %.1f %% against "
          "%.1f %%, %+.1f; words alone %.1f %%; within %.1f -- no worse)" % (
              "no worse than" if dd > -NOT_WORSE else "worse than", mid(device, SIX), mid(files, SIX), dd,
              mid(words, SIX), NOT_WORSE))
    dh = device["home"] - words["home"]
    print("  R: the device with memories %s (%.1f %% against %.1f %% of words alone, %+.1f; within %.1f -- kept)" % (
        "keeps the home" if dh > -HOLDS else "does not keep the home", device["home"], words["home"], dh, HOLDS))
    du = mid(device, NONE) - mid(words, NONE)
    print("  U: the memories %s the kinds with no example (DROP and BioASQ under the route: %.1f %% in the middle "
          "against %.1f %% of words alone, %+.1f; the threshold is -%.1f)" % (
              "do not harm" if du > -HARM else "harm", mid(device, NONE), mid(words, NONE), du, HARM))

    print()
    print("  for reading, no rule:")
    g_whole = m("whole") - m("words")
    print("    the share of the whole school (%+.1f over words in the middle): the file of %d examples %.2f, the "
          "memory %.2f, its line %.2f, one memory with no kind told %.2f, the line of one memory %.2f; the memory "
          "of %s examples: %s" % (
              g_whole, FEW, g_file / g_whole, g_mem / g_whole, (m("line") - m("words")) / g_whole,
              (m("pool") - m("words")) / g_whole, (m("pline") - m("words")) / g_whole,
              " and ".join("%d" % n for n in SIZES),
              " and ".join("%.2f" % ((m("m%d" % n) - m("words")) / g_whole) for n in SIZES)))
    print("    F1 in the middle of the four: words %.1f %%, the file %.1f %%, the memory %.1f %%" % (
        m("f1_words"), m("f1_few"), m("f1_mem")))
    only = lost = both = 0
    for x in OWN:
        a, b = of("mem", "mem-%s" % x, x), of("nall", "words", x)
        both, only, lost = both + int((a * b).sum()), only + int((a * (1 - b)).sum()), lost + int(((1 - a) * b).sum())
    print("    the pairs of answers, the four sets together: both right %d, only the memory %d, only words %d (such "
          "a split by chance: %.3f)" % (both, only, lost, V.chance(only, lost)))
    only = lost = both = 0
    for x in OWN:
        a, b = of("mem", "mem-%s" % x, x), of("nfew", x, x)
        both, only, lost = both + int((a * b).sum()), only + int((a * (1 - b)).sum()), lost + int(((1 - a) * b).sum())
    print("    the memory and the file: both right %d, only the memory %d, only the file %d; one of the two is right "
          "at %.1f %% of the questions of the four sets" % (
              both, only, lost, 100.0 * (both + only + lost) / max(sum(len(idx[x]) for x in OWN), 1)))
    six = {c: pct(of("pool", "pool", c)) for c in SIX}
    print("    one memory and no route: %.1f %% at home (words alone %.1f), %.1f %% on the four sets, %.1f %% on DROP "
          "and BioASQ (words alone %.1f), %.1f %% on the six sets" % (
              other["home"]["pool"], other["home"]["words"], m("pool"), mid(six, NONE), mid(words, NONE),
              mid(six, SIX)))
    print("    the device keeps of its home number on the six sets: %.2f with memories, %.2f with files, %.2f words "
          "alone" % (mid(device, SIX) / device["home"], mid(files, SIX) / files["home"],
                     mid(words, SIX) / words["home"]))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    for name in ("remember", "read"):
        p = sub.add_parser(name)
        p.add_argument("--span", required=True)
        p.add_argument("--counts", required=True)
        p.add_argument("--states", required=True)
        p.add_argument("--cache", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--part")
        p.add_argument("--batch", type=int, default=64)
        if name == "remember":
            p.add_argument("--name", required=True)
            p.add_argument("--take", type=int, default=256)
            p.add_argument("--cond", help="only the questions of this set (a text of several sets)")
        else:
            p.add_argument("--mem", nargs="+", required=True)
            p.add_argument("--law", required=True)
    p = sub.add_parser("choose")
    p.add_argument("--mem", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("decide")
    p.add_argument("--questions", required=True)
    p.add_argument("--pages", required=True)
    p.add_argument("--law-route", required=True)
    p.add_argument("--part", choices=("dev", "test"), required=True)
    p.add_argument("--answers", required=True)
    p.add_argument("--few", required=True)
    p.add_argument("--all", required=True)
    p.add_argument("--gold-news", required=True)
    p.add_argument("--trial", action="store_true")
    args = ap.parse_args()
    dict(remember=remember, choose=choose, read=read, decide=decide)[args.what](args)


if __name__ == "__main__":
    main()
