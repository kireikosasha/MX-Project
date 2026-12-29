"""Stage 210: a skill is a file.  The reader of the device as it is (blind.pt of stage 177: taught on the questions of
SQuAD only) is taught further from the weights it has on the first K questions of a school text of another set
(the texts of stage 199: the questions of a set stand there in a random order, so the first K are a random K), and
of nothing else: the reader that comes out is the reader of one kind of questions.  The school is the school of
tune199.py (the runs of words that are the answer share the probability, blocks in a random order, the same step
and the same fall of it); the blocks hold at most K questions, and the epochs are as many as give the number of
steps asked for (--steps), at least --epochs.  No epoch is chosen: the weights after the last one are kept.
Before the first step and after the epochs 1, 2, 4, 8, ... and the last one the reader answers the dev half of
the questions of SQuAD that stand alone under their pages: what a reader of one kind forgets of the home; these
numbers are for reading only.

    python tune210.py --span BLIND.pt --counts C --school S --school-cache C --take K --dev D --dev-cache C
                      --gold gold.json --out SKILL.pt [--epochs 4] [--steps 64] [--lr 1e-3] [--batch 64] [--seed N]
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
sys.path.insert(0, os.path.join(os.environ.get("MX_RESULTS") or os.path.join(HERE, ".."), "stage177"))
import span177 as B  # noqa: E402  (it puts the stages of the pointer on the path)

S, P, CANDS, LN2, log = B.S, B.P, B.CANDS, B.LN2, B.log


def tune(args):
    assert len(args.school) == len(args.school_cache), "what the reader takes of every school"
    device, tables = B.devices_of(args)
    k = torch.load(args.span, weights_only=True, map_location="cpu")
    span = B.Span(**k["shape"])
    span.load_state_dict(k["model"])
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    counts = P.counts_of(args.counts)
    with open(args.gold) as fh:
        gold = json.load(fh)
    texts, kept = [], []
    for f, c in list(zip(args.school, args.school_cache)) + [(args.dev, args.dev_cache)]:
        texts.append(S.text_of(f, c, counts))
        kept.append(B.kept_of(texts[-1], span.attend, device, tables))
    dev, kdev = texts.pop(), kept.pop()
    rows = np.flatnonzero(dev[1]["part"] == "dev")
    assert len(rows) and all(str(u) in gold for u in dev[1]["uuid"][rows]), "the answers of the dev half"
    longest = span.longest
    for t in texts + [dev]:  # the reader came for such texts
        assert int(t[1]["longest"]) == longest and t[1]["asked"].shape[1] == k["shape"]["dim"]
        assert t[1]["feats"].shape[-1] == k["shape"]["nf"] and t[0].table.shape[1] == k["shape"]["state"]
    span = span.to(device)
    has = [np.unique(t[1]["tb"]) for t in texts]  # the answers that are runs among the candidates
    whole = [len(h) for h in has]
    if args.take:  # the first K of them, as they stand in the text
        has = [h[:args.take] for h in has]
    batch = min(args.batch, min(len(h) for h in has))
    blocks = sum(len(range(0, len(h) - batch + 1, batch)) for h in has)
    epochs = max(args.epochs, math.ceil(args.steps / blocks))
    marks = []
    for t in texts:
        m = torch.zeros((len(t[1]["n"]), CANDS, longest), dtype=torch.bool)
        tb, ti, tj = (torch.from_numpy(t[1][name]) for name in ("tb", "ti", "tj"))
        m[tb, ti, tj - ti] = True
        marks.append(m.to(device))
    names = [os.path.basename(f.rstrip("/")) for f in args.school]
    log("TUNE210 on %s (the states of the cell on %s): the reader %s of %d weights (epoch %d) is taught further on "
        "the first answers of the schools that are runs among the candidates: %s; %d epochs of %d blocks of %d "
        "questions (%d steps), the step %g, the weights after the last epoch are kept; the %d answers of the dev "
        "half of %s are for reading" % (
            device, tables, os.path.basename(args.span), sum(p.numel() for p in span.parameters()), k["epoch"],
            " + ".join("%s %d of %d (of %d questions)" % (name, len(h), n, len(t[1]["n"]))
                       for name, h, n, t in zip(names, has, whole, texts)),
            epochs, blocks, batch, epochs * blocks, args.lr, len(rows), os.path.basename(args.dev.rstrip("/"))))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    def asked():
        span.eval()
        return B.marks_of(span, kdev, dev, rows, gold)

    t0 = time.time()
    em, f1 = asked()
    log("epoch 0, the reader as it came (%.0f s): the dev half: the exact match %.1f %%, F1 %.1f %% of %d answers" % (
        time.time() - t0, em, f1, len(rows)))
    opt = torch.optim.Adam(span.parameters(), lr=args.lr)
    order = [(t, s) for t, h in enumerate(has) for s in range(0, len(h) - batch + 1, batch)]
    assert len(order) == blocks
    total, done, t1 = epochs * len(order), 0, time.time()
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        span.train()
        perms = [rng.permutation(h) for h in has]
        cost, seen = np.zeros(len(texts)), np.zeros(len(texts))
        for i in rng.permutation(len(order)):
            t, s = order[i]
            sel = torch.from_numpy(np.sort(perms[t][s:s + batch])).to(device)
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
        if epoch & (epoch - 1) and epoch != epochs:  # the home is asked after the epochs 1, 2, 4, 8, ... and the last
            continue
        t0 = time.time() - t0
        em, f1 = asked()
        log("epoch %d taught (%.1f s): a right run costs %.3f bits in the school; the dev half of the home: the "
            "exact match %.1f %%, F1 %.1f %% of %d answers" % (
                epoch, t0, cost.sum() / LN2 / max(seen.sum(), 1), em, f1, len(rows)))
    model = {name: v.detach().cpu().clone() for name, v in span.state_dict().items()}
    torch.save(dict(model=model, shape=span.shape, epoch=epochs, dev=[em, f1], start=os.path.basename(args.span),
                    start_epoch=k["epoch"], schools=names, take=[len(h) for h in has]), args.out + ".new")
    os.replace(args.out + ".new", args.out)
    log("TUNE210 done: %d questions, %d steps in %.0f seconds with the looks at the home; the weights after epoch "
        "%d are kept (at home the exact match %.1f %%, F1 %.1f %% of the dev half), a file of %d bytes: %s" % (
            sum(len(h) for h in has), total, time.time() - t1, epochs, em, f1, os.path.getsize(args.out), args.out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--span", required=True, help="the reader that is taught further (blind.pt of stage 177)")
    ap.add_argument("--counts", required=True)
    ap.add_argument("--school", nargs="+", required=True, help="the kept states of the school texts")
    ap.add_argument("--school-cache", nargs="+", required=True, help="what the reader takes of them (free186.py)")
    ap.add_argument("--dev", required=True, help="the kept states of the text of the questions alone (alone8)")
    ap.add_argument("--dev-cache", required=True)
    ap.add_argument("--gold", required=True, help="the answers people gave (gold175.py)")
    ap.add_argument("--out", required=True, help="the reader taught further")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--take", type=int, default=0, help="only the first K answers of every school (0: all)")
    ap.add_argument("--steps", type=int, default=64,
                    help="at least so many steps: more epochs when the school is small")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto", help="auto: the card if there is one")
    ap.add_argument("--tables", default="same", choices=("same", "cpu"),
                    help="where the states of the cell are kept: on the device of the reader or in the memory")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    tune(args)


if __name__ == "__main__":
    main()
