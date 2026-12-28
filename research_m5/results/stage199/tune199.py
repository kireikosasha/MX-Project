"""Stage 199: the reader of the device goes to school again, on questions of several sets.  The reader as it is
(blind.pt of stage 177: taught on the questions of SQuAD only, five school texts, five epochs) is taught further from
the weights it has, on the school texts named: a school text of SQuAD with texts of other sets (text199.py), or the
school text of SQuAD alone -- the control that says what more steps alone give.  The school is the school of
span177.py teach (the runs of words that are the answer share the probability, blocks of a text in a random
order, the same step and the same fall of it), with fewer epochs and no choice of an epoch: the weights after the
last epoch are kept.  Before the first step and after every epoch the reader answers the dev half of the
questions of SQuAD that stand alone under their pages; these numbers are for reading only.

    python tune199.py --span BLIND.pt --counts C --school S [S ...] --school-cache C [C ...] --dev D --dev-cache C
                      --gold gold.json --out TUNED.pt [--epochs 4] [--lr 1e-3] [--batch 64] [--blocks N] [--seed N]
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
sys.path.insert(0, os.path.join(HERE, "..", "stage177"))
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
    marks = []
    for t in texts:
        m = torch.zeros((len(t[1]["n"]), CANDS, longest), dtype=torch.bool)
        tb, ti, tj = (torch.from_numpy(t[1][name]) for name in ("tb", "ti", "tj"))
        m[tb, ti, tj - ti] = True
        marks.append(m.to(device))
    names = [os.path.basename(f.rstrip("/")) for f in args.school]
    log("TUNE199 on %s (the states of the cell on %s): the reader %s of %d weights (epoch %d) is taught further on "
        "the answers of the schools that are runs among the candidates: %s; %d epochs, the step %g, the weights "
        "after the last epoch are kept; the %d answers of the dev half of %s are for reading" % (
            device, tables, os.path.basename(args.span), sum(p.numel() for p in span.parameters()), k["epoch"],
            " + ".join("%s %d of %d" % (name, len(h), len(t[1]["n"])) for name, h, t in zip(names, has, texts)),
            args.epochs, args.lr, len(rows), os.path.basename(args.dev.rstrip("/"))))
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
        log("epoch %d taught (%.0f s): a right run costs %.3f bits in the schools (%s); the dev half: the exact "
            "match %.1f %%, F1 %.1f %% of %d answers" % (
                epoch, time.time() - t0, cost.sum() / LN2 / max(seen.sum(), 1), ", ".join(
                    "%s %.3f" % (name, c / LN2 / max(n, 1)) for name, c, n in zip(names, cost, seen)),
                em, f1, len(rows)))
    model = {name: v.detach().cpu().clone() for name, v in span.state_dict().items()}
    torch.save(dict(model=model, shape=span.shape, epoch=args.epochs, dev=[em, f1],
                    start=os.path.basename(args.span), start_epoch=k["epoch"], schools=names), args.out + ".new")
    os.replace(args.out + ".new", args.out)
    log("TUNE199 done: the weights after epoch %d are kept (the exact match %.1f %%, F1 %.1f %% of the dev half): "
        "%s" % (args.epochs, em, f1, args.out))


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
    ap.add_argument("--blocks", type=int, default=0, help="a trial: only so many blocks, picked at random")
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
