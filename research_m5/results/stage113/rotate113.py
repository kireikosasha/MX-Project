"""Stage 113: the cell reads more text than fits in memory at once.

lm113.py teaches the network on the same 8 MB in every epoch.  Here every
epoch takes a new piece of the 90 MB of training text: in epoch e the network
is taught on piece e, and the memory of the corpus that a training document
looks into is the other half of the documents of piece e plus all the rest of
the 90 MB (as in lm113.py).  The valid and the test text look into the memory
of all 90 MB, the same in every epoch.  Everything else - the cell, the
features, the gate, the stack, the rate schedule of train_stream (warm-up,
cosine over all the steps), the choice of the best epoch by valid - is
lm113.py unchanged.

    python rotate113.py --enwik8 PATH/enwik8 --test standard --hidden 256 --epochs 6
    python rotate113.py --enwik8 PATH/enwik8 --test dev ...      (test = bytes 92.5..95 MB)

With --point FILE each run of the script teaches one epoch, keeps the weights,
the optimizer and the place in FILE and stops; run it again until it prints
RESULT.  Every epoch then starts in a fresh process, so the memory of a long
run cannot creep from epoch to epoch (rotate113.sh does this).
"""
import argparse
import gc
import hashlib
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn

import lm113 as lm

MB = 10 ** 6
SHA256 = "2b49720ec4d78c3c9fabaee6e4179a5e997302b3a70029f30f2d582218c024a8"


class Text:
    """A split made from bytes: documents begin where a line "  <page>" begins."""

    def __init__(self, x, first_source=0):
        starts = [0]
        at = x.find(b"\n  <page>")
        while at >= 0:
            if 0 < at + 1 < len(x) and at + 1 > starts[-1]:
                starts.append(at + 1)
            at = x.find(b"\n  <page>", at + 1)
        begins = np.array(starts, dtype=np.int64)
        ends = np.concatenate([begins[1:], [len(x)]])
        self.x = np.frombuffer(x, dtype=np.uint8).copy()
        self.n = len(self.x)
        self.starts = np.zeros(self.n, dtype=bool)
        self.starts[begins] = True
        self.doc = np.repeat(np.arange(len(ends), dtype=np.int32), ends - begins)
        source = np.arange(first_source, first_source + len(ends), dtype=np.int32)
        self.half = (source % 2).astype(np.int8)[self.doc]
        self.prev = np.concatenate([[lm.BOS], self.x[:-1].astype(np.int64)])
        self.prev[self.starts] = lm.BOS
        self.docs = [x[b:e] for b, e in zip(begins, ends)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enwik8", required=True)
    ap.add_argument("--test", choices=("standard", "dev"), required=True)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--piece", type=float, default=8, help="MB of text the network is taught on in one epoch")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--small", type=float, default=0, help="a quick check: use only the first N MB of enwik8")
    ap.add_argument("--point", default="", help="teach one epoch per run, keeping the place in this file")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    began = time.time()
    data = open(args.enwik8, "rb").read()
    assert len(data) == 10 ** 8 and hashlib.sha256(data).hexdigest() == SHA256, "not enwik8"
    if args.small:
        # the same layout in miniature: valid and test after the training text
        cut = int(args.small * MB)
        data, train_end, valid, test = data[:cut], int(cut * 0.8), (int(cut * 0.8), int(cut * 0.85)), (int(cut * 0.9), cut)
    else:
        train_end, valid = 90 * MB, (90 * MB, 91 * MB)
        test = (95 * MB, 100 * MB) if args.test == "standard" else (92 * MB + MB // 2, 95 * MB)
    piece = int(args.piece * MB)
    cuts = list(range(0, train_end - piece + 1, piece))[:args.epochs]
    assert len(cuts) == args.epochs, "not enough text for so many pieces"
    valid_t, test_t = Text(data[valid[0]:valid[1]]), Text(data[test[0]:test[1]])
    first = Text(data[cuts[0]:cuts[0] + piece])
    pairs = lm.laws.find_stack(first.docs, log=lm.log)
    closers = [p[1] for p in pairs]
    lm.log("enwik8 rotate: %d pieces of %d bytes, valid %d, test %d (%s) bytes" % (
        len(cuts), piece, valid_t.n, test_t.n, args.test))
    lm.log("stack  " + ", ".join("%r %r support %.3f misfit %.4f" % (bytes([a]), bytes([b]), s, m) for a, b, s, m in pairs))
    model = lm.Reader(args.hidden, closers=closers, experts=lm.EXPERTS, signals=lm.SIGNALS)
    lm.log("model dm  weights %d" % lm.weights(model))
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    streams, steps, clip, report = 32, 128, 1.0, 200
    per_epoch = (piece // streams) // steps
    total, done, run, best = args.epochs * per_epoch, 0, 0.0, None
    first_epoch, earlier = 0, 0.0
    if args.point and os.path.exists(args.point):
        point = torch.load(args.point, weights_only=False)
        model.load_state_dict(point["model"])
        opt.load_state_dict(point["opt"])
        torch.set_rng_state(point["rng"])
        done, run, best, first_epoch, earlier = point["done"], point["run"], point["best"], point["epoch"], point["minutes"]
        lm.log("continued after epoch %d" % first_epoch)
    lessons = None
    feats = lesson = train = None
    for epoch, at in enumerate(cuts):
        if epoch < first_epoch:
            continue
        # the features of the last piece go before those of the next are built (they need about 5 GB)
        lessons = lesson = feats = train = None
        gc.collect()
        train = Text(data[at:at + piece], first_source=at)
        rest = Text(data[0:at] + data[at + piece:train_end], first_source=10 ** 6)
        t0 = time.time()
        feats = lm.exact_parts(train, valid_t, test_t, pairs, rest)
        del rest
        lm.log("epoch %d: piece %d..%d MB, exact parts ready in %.0f s" % (epoch + 1, at // MB, (at + piece) // MB,
                                                                              time.time() - t0))
        lessons = [lm.Lesson(s, feats[n]) for n, s in (("train", train), ("valid", valid_t), ("test", test_t))]
        lesson = lessons[0]
        length = lesson.n // streams
        base = torch.arange(streams)[:, None] * length
        state, t1, start = None, time.time(), done
        for s in range(per_epoch):
            rate = args.lr * min(1.0, (done + 1) / 100) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * done / total)))
            for group in opt.param_groups:
                group["lr"] = rate
            idx = base + s * steps + torch.arange(steps)[None, :]
            ll, _, state = lm.read(model, lesson, idx, state, True)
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
        best = lm.keep_best(model, best, epoch, lm.evaluate_stream(model, lessons[1], True)["bits"])
        if args.point:
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), rng=torch.get_rng_state(), done=done,
                            run=run, best=best, epoch=epoch + 1, minutes=earlier + (time.time() - began) / 60),
                       args.point + ".new")
            os.replace(args.point + ".new", args.point)
            if epoch + 1 < len(cuts):
                return
    lm.restore_best(model, best)
    out = {w: lm.evaluate_stream(model, lessons[i], True)["bits"] for w, i in (("valid", 1), ("test", 2))}
    label = "rotate-dm-%d" % args.hidden + ("-small" if args.small else "")
    lm.log("RESULT enwik8%s %s weights %d valid %.4f test %.4f minutes %.1f" % (
        "" if args.test == "standard" else "-dev", label, lm.weights(model), out["valid"], out["test"],
        earlier + (time.time() - began) / 60))
    if args.point and os.path.exists(args.point):
        os.remove(args.point)


if __name__ == "__main__":
    main()
