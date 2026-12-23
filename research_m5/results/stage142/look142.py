"""Stage 142, a reading after the run: what a pointer does at the answers of the question text of stage 139.  At the
place where a plain answer begins: how much weight goes to "none of them", how much to the candidates that are the
first word of the answer, and whether the candidate with the most weight is that word.  For each pointer given.

    python look142.py --heads ../stage141/data/pointer.pt data/pointer.pt [--split test]
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage141"))
import point141  # noqa: E402
import cache114 as cache  # noqa: E402
import foreign123  # noqa: E402

KEEP = os.path.join(HERE, "..", "stage124", "data", "models", "enwik8__rotate124-foreign-s256-depth2-dm-256-e33.keep")
Q = os.path.join(HERE, "..", "stage139", "data")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heads", nargs="+", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--text", default=os.path.join(Q, "facts8"))
    ap.add_argument("--cache", default=os.path.join(Q, "cache-facts"))
    ap.add_argument("--foreign", default=os.path.join(Q, "tables", "size-08115"))
    ap.add_argument("--probes", default=os.path.join(Q, "probes.jsonl"))
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    model, pairs, hidden = point141.cell_of(KEEP)
    data = open(args.text, "rb").read()
    memory = foreign123.Foreign(args.foreign)
    _, valid, test = cache.layout(data, "standard")
    lo, hi = valid if args.split == "valid" else test
    text = cache.Text(data[lo:hi])
    lesson = foreign123.Lesson(text, foreign123.split_features(args.cache, args.split, pairs, memory, text))
    points = point141.points_of(model, lesson, text.x, text.doc, hidden)
    del lesson, memory
    with open(args.probes) as fh:
        probes = [p for p in map(json.loads, fh) if p["split"] == args.split and p["form"] == "plain"
                  and (p["cond"] == "sentence" or (p["cond"] == "page" and p["in_passage"]))]
    new = {r for i, r in enumerate(sorted({p["relation"] for p in probes})) if i % 3 == 0}
    where = {int(a): i for i, a in enumerate(points.at)}
    pts = np.array([where[p["at"]] for p in probes])
    order = np.argsort(pts)
    pts, probes = pts[order], [probes[i] for i in order]
    print("%s: %d plain answers with the sentence or with the page that holds the answer" % (args.split, len(pts)))
    for path in args.heads:
        k = torch.load(path, weights_only=True, map_location="cpu")
        head = point141.Pointer(hidden)
        head.load_state_dict(k["model"])
        head.eval()
        rows = []
        with torch.no_grad():
            for s in range(0, len(pts), 64):
                part = pts[s:s + 64]
                logw, _, there, lead, clen = point141.weights_of(head, points, part)
                w = np.exp(np.asarray(logw, dtype=np.float64))
                right = there & (lead >= clen) & (clen == points.run[part][:, None])
                top = w[:, 1:].argmax(1)
                for b in range(len(part)):
                    rows.append((w[b, 0], (w[b, 1:] * right[b]).sum(), bool(right[b, top[b]]), bool(right[b].any()),
                                 w[b, 1:].max()))
        rows = np.array(rows, dtype=np.float64)
        print("the pointer %s" % os.path.relpath(path, HERE))
        for cond in ("sentence", "page"):
            for name, pick in (("known relations", lambda p: p["relation"] not in new),
                               ("new relations", lambda p: p["relation"] in new)):
                sel = np.array([p["cond"] == cond and pick(p) for p in probes])
                r = rows[sel]
                print("  %-8s %-15s (%3d): 'none of them' gets %.2f on average and more than a half at %5.1f %%; the "
                      "words of the answer get %.2f on average, more than a half at %5.1f %%; the candidate with the "
                      "most weight is the answer at %5.1f %% (the answer is a candidate at %5.1f %%)" % (
                          cond, name, len(r), r[:, 0].mean(), 100 * (r[:, 0] > 0.5).mean(), r[:, 1].mean(),
                          100 * (r[:, 1] > 0.5).mean(), 100 * r[:, 2].mean(), 100 * r[:, 3].mean()))


if __name__ == "__main__":
    main()
