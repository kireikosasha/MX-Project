"""Stage 198: the reader of stage 182 goes to school again, on the pages of the larger library.  The reader as it is
(pair.pt of stage 182: taught on three pages a search over the words found among the paragraphs of the training set
of SQuAD) is taught further on questions of the schools with the pages the new search found for them among all the
748 thousand pages (school198.py): the runs whose text is the answer share the probability, where no page holds one
"no answer" gets it -- the school of pair182.py, on other pages and from the weights it has.

    python tune198.py --pair PAIR.pt --lib L1 [L2 ...] --pages slib-pages.jsonl --found found.jsonl --apart Q
                      --apart-probes apart-probes.jsonl --counts C --gold gold.json --out TUNED.pt
                      [--many 5] [--epochs 4] [--batch 32] [--lr 3e-4] [--share 1.0] [--seed N]

Before the first step and after every epoch the reader answers the dev half from the first --many pages found; the
weights that answer it best are kept, and those are the weights it came with when no epoch is better (epoch 0).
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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage182"))
import pair182 as B  # noqa: E402

INF, LN2, log = B.INF, B.LN2, B.log


def tune(args):
    k = torch.load(args.pair, weights_only=True, map_location="cpu")
    pair = B.Pair(**k["shape"])
    pair.load_state_dict(k["model"])
    args.attend = pair.attend
    device, lib, questions, pairs, found = B.load(args, ("taught", "dev"))
    pair = pair.to(device)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    with open(args.gold) as fh:
        gold = json.load(fh)
    school, dev = [r for r in found if r["part"] == "taught"], [r for r in found if r["part"] == "dev"]
    assert school and dev and all(r["uuid"] in gold for r in dev), "the questions of the school and of the dev half"
    if args.share < 1.0:  # a trial
        school = [school[i] for i in sorted(rng.choice(len(school), max(int(args.share * len(school)), args.batch),
                                                       replace=False))]
    R, longest = args.many, pair.longest
    qf, ql = questions.words([r["uuid"] for r in school])
    pg = np.array([r["found"][:R] for r in school], dtype=np.int64)
    assert pg.shape == (len(school), R), "fewer pages were found than are taught"
    first = pairs.shape(np.repeat(qf, R), np.repeat(ql, R), pg.reshape(-1))[0].reshape(len(school), R)
    # the right runs: the question, which of its pages, the first word, the words more
    tq, tr, ti, td = [], [], [], []
    for q, r in enumerate(school):
        answer = r["obj"].encode()
        for j in range(R):
            for i, d in lib.runs(int(pg[q, j]), int(first[q, j]), answer, longest):
                tq.append(q)
                tr.append(j)
                ti.append(i)
                td.append(d)
    tq, tr, ti, td = (np.array(a, dtype=np.int64) for a in (tq, tr, ti, td))
    ptr = np.searchsorted(tq, np.arange(len(school) + 1))
    has = ptr[1:] > ptr[:-1]
    home = np.array([r["home"] in r["found"][:R] for r in school])
    log("TUNE198 on %s (the states of the cell on %s): the reader %s of %d weights (epoch %d) is taught further on "
        "%d questions of the schools, each with the first %d pages found for it among the pages of the larger "
        "library (%d pages are read here): the page of the question is among them for %.1f %%, a run that is the "
        "answer for %.1f %% (%d runs; the other questions teach \"no answer\"); the epoch is chosen by the %d "
        "questions of the dev half with their first %d pages found" % (
            device, pairs.tables, os.path.basename(args.pair), sum(p.numel() for p in pair.parameters()),
            k["epoch"], len(school), R, lib.pages, 100.0 * home.mean(), 100.0 * has.mean(), len(tq), len(dev), R))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    def asked():
        pair.eval()
        got = B.answers_of(pair, pairs, questions, dev, [R], own=False)
        em, f1 = B.marks_of(got, dev, gold, str(R))
        return em, f1, 100.0 * float(np.mean([g[str(R)]["none"] > math.log(0.5) for g in got]))

    def keep(epoch, em, f1):
        model = {name: v.detach().cpu().clone() for name, v in pair.state_dict().items()}
        torch.save(dict(model=model, shape=pair.shape, epoch=epoch, dev=[em, f1], many=R,
                        start=os.path.basename(args.pair), start_epoch=k["epoch"]), args.out + ".new")
        os.replace(args.out + ".new", args.out)

    t0 = time.time()
    em, f1, silent = asked()
    log("epoch 0, the reader as it came (%.0f s): the dev half, the first %d pages found: the exact match %.1f %%, "
        "F1 %.1f %% of %d answers; \"no answer\" gets more than a half at %.1f %%" % (
            time.time() - t0, R, em, f1, len(dev), silent))
    best, best_epoch = (em, f1), 0
    keep(0, em, f1)
    opt = torch.optim.Adam(pair.parameters(), lr=args.lr)
    steps = len(school) // args.batch
    total, done = args.epochs * steps, 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        pair.train()
        perm = rng.permutation(len(school))
        cost, seen = torch.zeros((), device=device), 0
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
        em, f1, silent = asked()
        log("epoch %d taught (%.0f s): the right answer costs %.3f bits in the school; the dev half, the first %d "
            "pages found: the exact match %.1f %%, F1 %.1f %% of %d answers; \"no answer\" gets more than a half at "
            "%.1f %%" % (epoch, time.time() - t0, cost.item() / LN2 / max(seen, 1), R, em, f1, len(dev), silent))
        if (em, f1) > best:
            best, best_epoch = (em, f1), epoch
            keep(epoch, em, f1)
    log("TUNE198 done: kept epoch %d of %d (the exact match %.1f %%, F1 %.1f %% of the dev half): %s" % (
        best_epoch, args.epochs, best[0], best[1], args.out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", required=True, help="the reader that is taught further (pair.pt of stage 182)")
    ap.add_argument("--lib", nargs="+", required=True, help="the kept states of the texts of the pages, in order")
    ap.add_argument("--pages", required=True, help="slib-pages.jsonl of school198.py")
    ap.add_argument("--found", required=True, help="found.jsonl of school198.py")
    ap.add_argument("--apart", required=True, help="the kept states of the text where the questions stand apart")
    ap.add_argument("--apart-probes", required=True, help="where every question stands in it (text181.py)")
    ap.add_argument("--counts", required=True)
    ap.add_argument("--gold", required=True, help="the answers people gave (gold175.py)")
    ap.add_argument("--out", required=True, help="the reader taught further")
    ap.add_argument("--many", type=int, default=5, help="the pages found that a question is taught with")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=32, help="questions a step")
    ap.add_argument("--share", type=float, default=1.0, help="a trial: only this share of the questions")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto", help="auto: the card if there is one")
    ap.add_argument("--tables", default="same", choices=("same", "cpu"),
                    help="cpu: the states of the cell stay in the memory of the machine")
    tune(ap.parse_args())


if __name__ == "__main__":
    main()
