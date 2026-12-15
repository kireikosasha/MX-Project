"""Stage 114: rotate114.py with --guesses 1: the network and the gate also read
the guesses of the memories (tops114.py); with --guesses 0 it is rotate114.py;
--guesses 2, 3, 4: the cell of ahead114.py (the next bytes of the memories of
the document; the path of the guesses to the output; both); --guesses 5: that of
second114.py (the path to the output with the second guesses of the memories).
--no-test reads only the valid text (for choices made before the test is read).

rotate114.py: the cell of rotate113.py taught over the 90 MB several times.

rotate113.py teaches the network on a new piece of 8 MB in every epoch and
counts the memory of the corpus again for each piece.  Here the memory is
counted once (cache114.py) and an epoch costs the teaching of the piece and
the features of its 8 MB, so the network can go over the 88 MB of the pieces
more than once: epoch e is taught on piece e mod 11.  Everything else is
rotate113.py: the cell, the gate, the stack, the rate schedule (warm-up,
cosine over all the steps of all epochs), the best epoch by valid.

    python rotate114.py --enwik8 PATH/enwik8 --test standard --hidden 256 --epochs 33 \
        --cache data/cache-standard --point data/models/NAME.point

With --point each run of the script teaches one epoch and stops; run it again
until it prints RESULT (rotate114.sh).
"""
import argparse
import functools
import hashlib
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn

import ahead114
import cache114 as cache
import second114
import tops114 as tops
from cache114 import lm

SHA256 = "2b49720ec4d78c3c9fabaee6e4179a5e997302b3a70029f30f2d582218c024a8"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enwik8", required=True)
    ap.add_argument("--test", choices=("standard", "dev"), required=True)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--epochs", type=int, default=33)
    ap.add_argument("--piece", type=float, default=8, help="MB of text the network is taught on in one epoch")
    ap.add_argument("--streams", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--small", type=float, default=0, help="a quick check: use only the first N MB of enwik8")
    ap.add_argument("--cache", required=True, help="folder of the memory counted once")
    ap.add_argument("--point", default="", help="teach one epoch per run, keeping the place in this file")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--guesses", type=int, choices=(0, 1, 2, 3, 4, 5), required=True)
    ap.add_argument("--no-test", action="store_true")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    began = time.time()
    data = open(args.enwik8, "rb").read()
    assert len(data) == 10 ** 8 and hashlib.sha256(data).hexdigest() == SHA256, "not enwik8"
    train_end, valid, test = cache.layout(data, args.test, args.small)
    piece = int(args.piece * cache.MB)
    cuts = list(range(0, train_end - piece + 1, piece))
    begins = cache.doc_starts(data[:train_end])
    first = cache.Text(data[cuts[0]:cuts[0] + piece], first_source=0)
    pairs = lm.laws.find_stack(first.documents(), log=lm.log)
    del first
    closers = [p[1] for p in pairs]
    cache.build(data, pairs, args.cache, args.test, args.small)
    if args.guesses:
        tops.build(data, pairs, args.cache, args.test, args.small)
    if args.guesses in (2, 3, 4):
        ahead114.build(data, pairs, args.cache, args.test, args.small)
    if args.guesses == 5:
        second114.build(data, pairs, args.cache, args.test, args.small)
    cell = {0: cache, 1: tops, 5: second114}.get(args.guesses, ahead114)
    Reader, Lesson = (cell.Reader, cell.Lesson) if args.guesses else (lm.Reader, lm.Lesson)
    if args.guesses in (2, 3, 4):
        Reader = functools.partial(ahead114.Reader, ahead=args.guesses in (2, 4), lift=args.guesses in (3, 4))
    features, split_features = cell.features, cell.split_features
    read = cell.read if args.guesses else lm.read
    evaluate = cell.evaluate_stream if args.guesses else lm.evaluate_stream
    lm.log("enwik8 rotate114: %d epochs over %d pieces of %d bytes, valid %d, test %d (%s) bytes" % (
        args.epochs, len(cuts), piece, valid[1] - valid[0], test[1] - test[0], args.test))
    lm.log("stack  " + ", ".join("%r %r support %.3f misfit %.4f" % (bytes([a]), bytes([b]), s, m) for a, b, s, m in pairs))
    model = Reader(args.hidden, closers=closers, experts=lm.EXPERTS, signals=lm.SIGNALS).to(args.device)
    lm.log("model dm  weights %d" % lm.weights(model))
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    streams, steps, clip, report = args.streams, 128, 1.0, 200
    per_epoch = (piece // streams) // steps
    total, done, run, best = args.epochs * per_epoch, 0, 0.0, None
    first_epoch, earlier = 0, 0.0
    if args.point and os.path.exists(args.point):
        point = torch.load(args.point, weights_only=False, map_location=args.device)
        model.load_state_dict(point["model"])
        opt.load_state_dict(point["opt"])
        torch.set_rng_state(point["rng"])
        done, run, best, first_epoch, earlier = point["done"], point["run"], point["best"], point["epoch"], point["minutes"]
        lm.log("continued after epoch %d" % first_epoch)
    valid_t = cache.Text(data[valid[0]:valid[1]])
    test_t = cache.Text(data[test[0]:test[1]])
    lessons = [None, Lesson(valid_t, split_features(args.cache, "valid", pairs)),
               None if args.no_test else Lesson(test_t, split_features(args.cache, "test", pairs))]
    for epoch in range(first_epoch, args.epochs):
        at = cuts[epoch % len(cuts)]
        t0 = time.time()
        view = cache.View(data, begins, at, piece, train_end)
        feats = features(view, pairs, args.cache)
        lm.log("epoch %d: piece %d..%d MB (pass %d), features ready in %.0f s" % (
            epoch + 1, at // cache.MB, (at + piece) // cache.MB, epoch // len(cuts) + 1, time.time() - t0))
        lesson = Lesson(view, feats)
        del view
        length = lesson.n // streams
        base = torch.arange(streams)[:, None] * length
        state, t1, start = None, time.time(), done
        for s in range(per_epoch):
            rate = args.lr * min(1.0, (done + 1) / 100) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * done / total)))
            for group in opt.param_groups:
                group["lr"] = rate
            idx = base + s * steps + torch.arange(steps)[None, :]
            ll, _, state = read(model, lesson, idx, state, True)
            state = tuple(v.detach() for v in state)
            loss = -ll.mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            done += 1
            run = loss.item() if done == 1 else 0.98 * run + 0.02 * loss.item()
            if done % report == 0:
                lm.log("step %5d of %d  bits %.4f  %.0f bytes a second" % (
                    done, total, run / math.log(2), (done - start) * streams * steps / (time.time() - t1)))
        best = lm.keep_best(model, best, epoch, evaluate(model, lessons[1], True)["bits"])
        lesson = feats = None
        if args.point:
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), rng=torch.get_rng_state(), done=done,
                            run=run, best=best, epoch=epoch + 1, minutes=earlier + (time.time() - began) / 60),
                       args.point + ".new")
            os.replace(args.point + ".new", args.point)
            if epoch + 1 < args.epochs:
                return
    lm.restore_best(model, best)
    out = {w: evaluate(model, lessons[i], True)["bits"] for w, i in (("valid", 1), ("test", 2)) if lessons[i]}
    label = "rotate114%s-dm-%d-e%d" % (("", "-guesses", "-ahead", "-lift", "-ahead-lift", "-second")[args.guesses],
                                        args.hidden, args.epochs) + (
        "-small" if args.small else "")
    lm.log("RESULT enwik8%s %s weights %d valid %.4f test %s minutes %.1f" % (
        "" if args.test == "standard" else "-dev", label, lm.weights(model), out["valid"],
        "%.4f" % out["test"] if "test" in out else "-", earlier + (time.time() - began) / 60))
    if args.point and os.path.exists(args.point):
        os.remove(args.point)


if __name__ == "__main__":
    main()
