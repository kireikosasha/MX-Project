"""Stage 124: rotate123.py on the standard test.  The cell of stage 123 (the cell of stage 116 with the foreign memory of
build123.py as five more experts) reads the 88 MB three times (33 epochs) and is read on the test; with --test-mask
(mask124.py) the bits of the test are also read without the places that stand in long verbatim copies in the foreign
text, as --mask does for valid.  Everything else is rotate123.py.

    python rotate124.py --depth 2 --size 256 --enwik8 PATH/enwik8 --test standard --hidden 256 --epochs 33 \
        --cache ../stage114/data/cache-standard --foreign ../stage123/data/cache-foreign \
        --mask ../stage123/data/valid-copies.npy --test-mask data/test-copies.npy --point data/models/NAME.point
"""
import argparse
import functools
import hashlib
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage123"))
sys.path.insert(0, os.path.join(HERE, "..", "stage120"))
sys.path.insert(0, os.path.join(HERE, "..", "stage116"))
sys.path.insert(0, os.path.join(HERE, "..", "stage114"))
import cache114 as cache  # noqa: E402
import second114  # noqa: E402
import foreign123  # noqa: E402
import tops114 as tops  # noqa: E402
from cache114 import lm  # noqa: E402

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
    ap.add_argument("--size", type=int, default=256, help="units of each LSTM after the byte LSTM")
    ap.add_argument("--depth", type=int, required=True, help="LSTMs in all, the byte LSTM with them")
    ap.add_argument("--foreign", required=True, help="folder of the foreign memory (build123.py)")
    ap.add_argument("--mask", default="", help="the places of valid in long copies (mask123.py)")
    ap.add_argument("--test-mask", default="", help="the places of the test in long copies (mask124.py)")
    ap.add_argument("--no-test", action="store_true")
    ap.add_argument("--keep", default="", help="write the kept weights (and what is needed to read them) here")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    began = time.time()
    data = open(args.enwik8, "rb").read()
    assert len(data) == 10 ** 8 and hashlib.sha256(data).hexdigest() == SHA256, "not enwik8"
    train_end, valid, test = cache.layout(data, args.test, args.small)
    for m, (lo, hi) in ((args.mask, valid), (args.test_mask, test)):
        assert not m or len(np.load(m)) == hi - lo, "the mask %s is not of its text" % m
    piece = int(args.piece * cache.MB)
    cuts = list(range(0, train_end - piece + 1, piece))
    begins = cache.doc_starts(data[:train_end])
    first = cache.Text(data[cuts[0]:cuts[0] + piece], first_source=0)
    pairs = lm.laws.find_stack(first.documents(), log=lm.log)
    del first
    closers = [p[1] for p in pairs]
    cache.build(data, pairs, args.cache, args.test, args.small)
    tops.build(data, pairs, args.cache, args.test, args.small)
    second114.build(data, pairs, args.cache, args.test, args.small)
    cell = foreign123
    foreign = foreign123.Foreign(args.foreign)
    Lesson = cell.Lesson
    Reader = functools.partial(foreign123.Reader, size=args.size, depth=args.depth)
    read, evaluate = cell.read, cell.evaluate_stream
    features = functools.partial(cell.features, foreign=foreign)
    lm.log("enwik8 rotate124: %d epochs over %d pieces of %d bytes, valid %d, test %d (%s) bytes" % (
        args.epochs, len(cuts), piece, valid[1] - valid[0], test[1] - test[0], args.test))
    lm.log("stack  " + ", ".join("%r %r support %.3f misfit %.4f" % (bytes([a]), bytes([b]), s, m) for a, b, s, m in pairs))
    lm.log("foreign memory: orders %s from %s" % (" ".join(map(str, foreign123.ORDERS)), args.foreign))
    model = Reader(args.hidden, closers=closers, experts=foreign123.EXPERTS, signals=foreign123.SIGNALS).to(args.device)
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
    lessons = [None, Lesson(valid_t, cell.split_features(args.cache, "valid", pairs, foreign, valid_t)), None]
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
            nll = -ll.mean().item()
            run = nll if done == 1 else 0.98 * run + 0.02 * nll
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
    if args.keep:
        torch.save(dict(model=model.state_dict(), hidden=args.hidden, slow=2, size=args.size, depth=args.depth,
                        share=False, foreign=args.foreign, orders=foreign123.ORDERS, pairs=pairs, cache=args.cache,
                        test=args.test), args.keep + ".new")
        os.replace(args.keep + ".new", args.keep)
    if not args.no_test:  # the features of the test only once, after the last epoch
        lessons[2] = Lesson(test_t, cell.split_features(args.cache, "test", pairs, foreign, test_t))
    out = {}
    for w, i in (("valid", 1), ("test", 2)):
        if lessons[i]:
            r = evaluate(model, lessons[i], True)
            out[w] = r["bits"]
            m = args.mask if w == "valid" else args.test_mask
            if m:
                mask = torch.from_numpy(np.load(m))
                assert len(mask) == len(r["ll"]), "the mask is not of the %s text" % w
                lm.log("%s without the long copies (%.2f %% of %s): %.4f bits" % (
                    w, 100 * mask.float().mean().item(), w, -r["ll"][~mask].mean().item() / math.log(2)))
    tag = "foreign-s%d-depth%d" % (args.size, args.depth)
    label = "rotate124-%s-dm-%d-e%d" % (tag, args.hidden, args.epochs) + (
        "-small" if args.small else "")
    lm.log("RESULT enwik8%s %s weights %d valid %.4f test %s minutes %.1f" % (
        "" if args.test == "standard" else "-dev", label, lm.weights(model), out["valid"],
        "%.4f" % out["test"] if "test" in out else "-", earlier + (time.time() - began) / 60))
    if args.point and os.path.exists(args.point):
        os.remove(args.point)


if __name__ == "__main__":
    main()
