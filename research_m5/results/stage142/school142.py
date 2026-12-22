"""Stage 142: the pointer of stage 141 goes to a school of reading.

The cell is frozen, as in stage 141.  The pointer starts from the one taught on plain text (--init) and is taught on
the taught part of the school (text142.py: pages that ask facts, bytes 95..100 MB of school8) -- on every point of
it, in blocks of 512 points in a row, with the same aim as before: the bits of the text.  So that it does not forget
plain text, blocks of a piece of enwik8 it has not seen are mixed in (one for every two blocks of the school).  After
each epoch the dev part of the school is read (bytes 90..91 MB: other facts of the same relations), and the pointer
with the most dev answers written is kept (an answer is written if each of its bytes gets more than a half).

    python school142.py --keep CELL.keep --init ../stage141/data/pointer.pt --school data/school8 \
        --school-cache data/cache-school --school-foreign data/tables/size-08115 --probes data/school-probes.jsonl \
        --plain PATH/enwik8 --plain-cache ../stage114/data/cache-standard --plain-foreign ../stage123/data/cache-foreign \
        --head data/pointer.pt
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
sys.path.insert(0, os.path.join(HERE, "..", "stage141"))
import point141  # noqa: E402
from point141 import LN2  # noqa: E402

HALF = math.log(0.5)


def dev_score(points, head, probes, batch):
    """The dev part read with the pointer: the share of answers written (with the sentence; with the page, where the
    page holds the answer; of both), the bits of an answer, the bits of a byte."""
    with torch.no_grad():
        made = torch.cat([head.k(points.states(s, min(s + 65536, len(points.words))))
                          for s in range(0, len(points.words), 65536)])
        out, _ = point141.with_pointer(points, lambda pts: point141.weights_of(head, points, pts, made), batch)
    got = {"sentence": [], "page": []}
    bits = []
    for p in probes:
        seg = out[p["at"]:p["at"] + p["length"]]
        if p["in_passage"]:
            got[p["cond"]].append(bool((seg > HALF).all()))
            bits.append(-seg.sum() / LN2)
    both = got["sentence"] + got["page"]
    share = lambda v: 100.0 * sum(v) / max(len(v), 1)
    return dict(sentence=share(got["sentence"]), page=share(got["page"]), both=share(both), answers=len(both),
                bits=float(np.mean(bits)), all=float(-out.mean() / LN2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", required=True, help="the kept cell")
    ap.add_argument("--init", required=True, help="the pointer to start from (stage 141)")
    ap.add_argument("--school", required=True, help="school8 of text142.py")
    ap.add_argument("--school-cache", required=True)
    ap.add_argument("--school-foreign", required=True)
    ap.add_argument("--probes", required=True, help="school-probes.jsonl")
    ap.add_argument("--plain", required=True, help="enwik8")
    ap.add_argument("--plain-cache", required=True)
    ap.add_argument("--plain-foreign", required=True)
    ap.add_argument("--plain-piece", type=float, default=24, help="where the piece of plain text begins, MB")
    ap.add_argument("--plain-size", type=float, default=8, help="MB of plain text")
    ap.add_argument("--plain-share", type=float, default=0.5, help="blocks of plain text for a block of the school")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--head", required=True, help="the file of the kept pointer")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    import cache114 as cache
    import foreign123
    from cache114 import lm
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model, pairs, hidden = point141.cell_of(args.keep)
    k = torch.load(args.init, weights_only=True, map_location="cpu")
    assert k["hidden"] == hidden
    head = point141.Pointer(hidden)
    head.load_state_dict(k["model"])
    lm.log("SCHOOL142: the cell %s (frozen), the pointer %d weights from %s" % (
        os.path.basename(args.keep), sum(p.numel() for p in head.parameters()), args.init))

    data = open(args.school, "rb").read()
    memory = foreign123.Foreign(args.school_foreign)
    _, valid, test = cache.layout(data, "standard")
    parts = {}
    for name, (lo, hi) in (("valid", valid), ("test", test)):
        text = cache.Text(data[lo:hi])
        lesson = foreign123.Lesson(text, foreign123.split_features(args.school_cache, name, pairs, memory, text))
        parts[name] = point141.points_of(model, lesson, text.x, text.doc, hidden)
        del lesson
    del data, memory
    dev, school = parts["valid"], parts["test"]
    with open(args.probes) as fh:
        probes = [p for p in map(json.loads, fh)]
    dev_probes = [p for p in probes if p["split"] == "valid"]
    lm.log("the school: the taught part %d points (%d words), read by the cell at %.4f bits; the dev part %d points, "
           "%.4f bits, %d answers" % (len(school.at), len(school.words), school.bits, len(dev.at), dev.bits, len(dev_probes)))

    data = open(args.plain, "rb").read()
    train_end, _, _ = cache.layout(data, "standard")
    begins = cache.doc_starts(data[:train_end])
    memory = foreign123.Foreign(args.plain_foreign)
    view = cache.View(data, begins, int(args.plain_piece * cache.MB), int(args.plain_size * cache.MB), train_end)
    lesson = foreign123.Lesson(view, foreign123.features(view, pairs, args.plain_cache, foreign=memory))
    plain = point141.points_of(model, lesson, view.x, view.text.doc[view.skip:view.skip + view.size], hidden)
    del lesson, view, data, memory
    lm.log("plain text: %g..%g MB of %s, %d points, read by the cell at %.4f bits" % (
        args.plain_piece, args.plain_piece + args.plain_size, os.path.basename(args.plain), len(plain.at), plain.bits))

    def tell(epoch, d):
        lm.log("epoch %d  dev: written with the sentence %.1f %%, with the page that holds the answer %.1f %%, of both "
               "%.1f %% of %d; an answer costs %.2f bits; all bytes %.4f bits" % (
                   epoch, d["sentence"], d["page"], d["both"], d["answers"], d["bits"], d["all"]))

    def keep(epoch, d):
        torch.save(dict(model=head.state_dict(), hidden=hidden, cell=os.path.basename(args.keep), epoch=epoch,
                        dev=d), args.head + ".new")
        os.replace(args.head + ".new", args.head)

    os.makedirs(os.path.dirname(os.path.abspath(args.head)), exist_ok=True)
    best = dev_score(dev, head, dev_probes, args.batch)
    best_epoch = 0
    tell(0, best)
    keep(0, best)
    opt = torch.optim.Adam(head.parameters(), lr=args.lr)
    school_blocks = np.arange(0, len(school.at) - args.batch + 1, args.batch)
    plain_blocks = np.arange(0, len(plain.at) - args.batch + 1, args.batch)
    n_plain = min(int(len(school_blocks) * args.plain_share), len(plain_blocks))
    total, done = args.epochs * (len(school_blocks) + n_plain), 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        order = [(school, s) for s in school_blocks] + [(plain, s) for s in rng.choice(plain_blocks, n_plain, replace=False)]
        got = {id(school): 0.0, id(plain): 0.0}
        for i in rng.permutation(len(order)):
            points, s = order[i]
            pts = np.arange(s, s + args.batch)
            for group in opt.param_groups:
                group["lr"] = args.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * done / total)))
            logw, _, _, lead, clen = point141.weights_of(head, points, pts)
            gain = point141.gain_of(points, pts, logw, lead, clen)
            opt.zero_grad()
            (-gain.mean()).backward()
            nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            done += 1
            got[id(points)] += gain.sum().item()
        d = dev_score(dev, head, dev_probes, args.batch)
        lm.log("epoch %d taught: %d blocks of the school (the pointer takes %.4f bits a point off), %d of plain text "
               "(%.4f) (%.0f s)" % (epoch, len(school_blocks), got[id(school)] / LN2 / (len(school_blocks) * args.batch),
                                   n_plain, got[id(plain)] / LN2 / max(n_plain * args.batch, 1), time.time() - t0))
        tell(epoch, d)
        if (d["both"], -d["bits"]) > (best["both"], -best["bits"]):
            best, best_epoch = d, epoch
            keep(epoch, d)
    lm.log("SCHOOL142 done: kept epoch %d of %d (written %.1f %% of the dev answers, an answer costs %.2f bits): %s" % (
        best_epoch, args.epochs, best["both"], best["bits"], args.head))


if __name__ == "__main__":
    main()
