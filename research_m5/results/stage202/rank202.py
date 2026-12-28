"""Stage 202: the runs the reader weighs.  The reader of the device (span177.py) gives every run of at most 16 words
of the page a share and answers with the run of the greatest share.  Here the first runs of every question are kept,
so that the answer can be chosen again with a thing the reader does not know -- the kind of thing the question asks
for (stage 201):

    answer, logp, first, last   the run of the greatest share: what span177.py read gives
    top                         the first --keep different strings among the runs, with the logarithms of the shares
    best                        for each crude kind of thing (kinds199.thing: number, name, common) the first run of
                                that kind among the first --walk runs: the string, the logarithm, its place in the row

    python rank202.py --span SPAN.pt --counts C --states S --cache C.npz --out RUNS.jsonl [--part dev]

Nothing is taught.  The states of the cell and what the reader takes of a text are made as in stage 199.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage177"))
sys.path.insert(0, os.path.join(HERE, "..", "stage199"))
import span177 as R  # noqa: E402  (it puts stage 175 and the stages of the pointer on the path)
from kinds199 import thing  # noqa: E402

S, P = R.S, R.P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--span", required=True)
    ap.add_argument("--counts", required=True)
    ap.add_argument("--states", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--part", help="only the questions of this part (a trial: dev)")
    ap.add_argument("--keep", type=int, default=20, help="so many different strings are kept")
    ap.add_argument("--walk", type=int, default=400, help="so many runs are looked through for a run of each kind")
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()
    device = torch.device("cpu")
    span, k = R.span_of(args.span, device)
    text = S.text_of(args.states, args.cache, P.counts_of(args.counts))
    points, cache, _, starts = text
    assert int(cache["longest"]) == span.longest, "the readings were kept for runs of another length"
    rows = np.flatnonzero(cache["part"] == args.part) if args.part else np.arange(len(cache["n"]))
    kept = R.Kept(text, span.attend, device, device)
    x, out = np.asarray(points.x), {}
    with torch.no_grad():
        for s in range(0, len(rows), args.batch):
            sel = np.sort(rows[s:s + args.batch])
            sel = sel[cache["n"][sel] > 0]
            if not len(sel):
                continue
            lp = span(*kept.batch(torch.from_numpy(sel).to(device))).cpu()
            flat = lp.reshape(len(sel), -1)
            val, idx = flat.topk(min(args.walk, flat.shape[1]), dim=1)
            val, idx = val.numpy(), idx.numpy()
            for b, r in enumerate(sel):
                f = int(cache["nw"][r] - cache["n"][r])
                top, seen, best, first = [], set(), {}, None
                for place in range(idx.shape[1]):
                    v = float(val[b, place])
                    if not np.isfinite(v):
                        break
                    i, d = divmod(int(idx[b, place]), span.longest)
                    said = S.plain(x[starts[f + i]:points.ends[f + i + d]])
                    if first is None:
                        first = (said, v, i, i + d)
                    if said not in seen and len(top) < args.keep:
                        seen.add(said)
                        top.append([said, v])
                    kind = thing(said)
                    if kind not in best:
                        best[kind] = [said, v, place]
                    if len(best) == 3 and len(top) >= args.keep:
                        break
                out[int(r)] = (first, top, best)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    kinds = 0
    with open(args.out + ".new", "w") as fh:
        for r in rows:
            first, top, best = out.get(int(r), (("", float("-inf"), -1, -1), [], {}))
            kinds += len(best)
            fh.write(json.dumps(dict(
                uuid=str(cache["uuid"][r]), cond=str(cache["cond"][r]), part=str(cache["part"][r]), answer=first[0],
                logp=first[1], first=first[2], last=first[3], top=top, best=best)) + "\n")
    os.replace(args.out + ".new", args.out)
    S.log("RANK202 %s on %s: the runs of %d questions are kept (epoch %d); %.1f different strings and a run of %.2f "
          "kinds of thing a question on average: %s" % (
              os.path.basename(args.span), os.path.basename(args.states.rstrip("/")), len(rows), k["epoch"],
              float(np.mean([len(out[int(r)][1]) if int(r) in out else 0 for r in rows])) if len(rows) else 0.0,
              kinds / max(len(rows), 1), args.out))


if __name__ == "__main__":
    main()
