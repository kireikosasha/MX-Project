"""Stage 140: the teaching loop of mix137.py for any number of texts, with a start from kept weights.

The cell and the teaching are those of rotate123.py (the cell of stage 116 with --depth 2 and the foreign memory of
stage 122), as in mix137.py.  What is new:

  --text       one text or several, each of 10^8 bytes laid out as enwik8, each with its own memory (--cache) and its
               own foreign tables (--foreign);
  --teach      which of them give the pieces the network is taught on, in turn (by default all); the valid text of
               every text is read after every epoch, the weights are kept by the mean over the taught ones;
  --init       a kept cell whose weights the network starts with (the optimizer and the schedule of the step are new,
               those of a run from scratch).  With --init the valid texts are also read before any teaching
               ("epoch 0"): the numbers must be those of read136.py for the same cell.

    python more140.py --pairs-from A.keep --text PATH/elwik8 --cache C --foreign F --mask M \
        --depth 2 --size 256 --hidden 256 --epochs 11 --point data/models/NAME.point --keep data/models/NAME.keep
    python more140.py --pairs-from A.keep --init B.keep --text PATH/elwik8 PATH/enwik8 --teach 0 --cache C1 C2 \
        --foreign F1 F2 ...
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


class Source:
    """One text with its layout, its memory and its foreign tables.  A text that is only read keeps its valid lesson
    and lets its tables go."""

    def __init__(self, path, folder, foreign, mask, pairs, piece, small, taught):
        self.name = os.path.basename(path)
        self.data = open(path, "rb").read()
        assert len(self.data) == 10 ** 8, "%s is not 10^8 bytes" % path
        self.sha = hashlib.sha256(self.data).hexdigest()
        self.folder = folder
        self.train_end, self.valid, self.test = cache.layout(self.data, "standard", small)
        self.cuts = list(range(0, self.train_end - piece + 1, piece))
        cache.build(self.data, pairs, folder, "standard", small)
        tops.build(self.data, pairs, folder, "standard", small)
        second114.build(self.data, pairs, folder, "standard", small)
        self.foreign_folder = foreign
        memory = foreign123.Foreign(foreign)
        self.mask = torch.from_numpy(np.load(mask)) if mask else None
        text = cache.Text(self.data[self.valid[0]:self.valid[1]])
        self.lesson = foreign123.Lesson(text, foreign123.split_features(folder, "valid", pairs, memory, text))
        self.taught = taught
        if taught:
            self.begins = cache.doc_starts(self.data[:self.train_end])
            self.features = functools.partial(foreign123.features, foreign=memory)
        else:
            self.data = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", nargs="+", required=True, help="texts of 10^8 bytes, laid out as enwik8")
    ap.add_argument("--cache", nargs="+", required=True, help="the memory of each text")
    ap.add_argument("--foreign", nargs="+", required=True, help="the foreign tables of each text (build123.py)")
    ap.add_argument("--mask", nargs="*", default=[], help="the places of each valid in long copies")
    ap.add_argument("--teach", nargs="+", type=int, default=None, help="the texts the pieces come from (0 is the first)")
    ap.add_argument("--init", default="", help="a kept cell whose weights the network starts with")
    ap.add_argument("--pairs-from", required=True, help="a kept cell whose bracket pairs are used for every text")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--depth", type=int, required=True)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--epochs", type=int, default=11, help="in all; the taught texts take turns")
    ap.add_argument("--piece", type=float, default=8, help="MB of text the network is taught on in one epoch")
    ap.add_argument("--streams", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--small", type=float, default=0, help="a quick check: use only the first N MB of each text")
    ap.add_argument("--point", default="", help="teach one epoch per run, keeping the place in this file")
    ap.add_argument("--keep", default="", help="write the kept weights (and what is needed to read them) here")
    args = ap.parse_args()
    n = len(args.text)
    assert len(args.cache) == n and len(args.foreign) == n and len(args.mask) in (0, n)
    masks = list(args.mask) or [""] * n
    teach = list(range(n)) if args.teach is None else args.teach
    assert teach and all(0 <= t < n for t in teach) and len(set(teach)) == len(teach)
    torch.manual_seed(args.seed)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    began = time.time()
    pairs = [tuple(p) for p in torch.load(args.pairs_from, weights_only=True, map_location="cpu")["pairs"]]
    closers = [p[1] for p in pairs]
    piece = int(args.piece * cache.MB)
    sources = [Source(args.text[i], args.cache[i], args.foreign[i], masks[i], pairs, piece, args.small, i in teach)
               for i in range(n)]
    for s in sources:
        lm.log("text %s sha256 %s: %s, valid %d bytes, memory %s, foreign tables %s" % (
            s.name, s.sha, ("%d pieces of %d bytes" % (len(s.cuts), piece)) if s.taught else "only read",
            s.valid[1] - s.valid[0], s.folder, s.foreign_folder))
    taught = [sources[t] for t in teach]
    lm.log("more140: %d epochs, taught on %s; the pairs of %s are used for every text" % (
        args.epochs, " and ".join(s.name for s in taught), os.path.basename(args.pairs_from)))
    model = foreign123.Reader(args.hidden, closers=closers, experts=foreign123.EXPERTS, signals=foreign123.SIGNALS,
                              size=args.size, depth=args.depth)
    lm.log("model dm  weights %d" % lm.weights(model))

    def valid_bits():
        return [foreign123.evaluate_stream(model, s.lesson, True)["bits"] for s in sources]

    def line(epoch, bits):
        lm.log("epoch %d  valid %s" % (epoch, ", ".join("of %s %.4f" % (s.name, b) for s, b in zip(sources, bits))))

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    streams, steps, clip, report = args.streams, 128, 1.0, 200
    per_epoch = (piece // streams) // steps
    total, done, run, best = args.epochs * per_epoch, 0, 0.0, None
    first_epoch, earlier = 0, 0.0
    if args.point and os.path.exists(args.point):
        point = torch.load(args.point, weights_only=False, map_location="cpu")
        model.load_state_dict(point["model"])
        opt.load_state_dict(point["opt"])
        torch.set_rng_state(point["rng"])
        done, run, best, first_epoch, earlier = point["done"], point["run"], point["best"], point["epoch"], point["minutes"]
        lm.log("continued after epoch %d" % first_epoch)
    elif args.init:
        k = torch.load(args.init, weights_only=True, map_location="cpu")
        assert (k["hidden"], k["size"], k["depth"]) == (args.hidden, args.size, args.depth), "a cell of another size"
        assert [tuple(p) for p in k["pairs"]] == pairs, "a cell with other pairs"
        model.load_state_dict(k["model"])
        lm.log("the network starts with the weights of %s" % os.path.basename(args.init))
        line(0, valid_bits())
    for epoch in range(first_epoch, args.epochs):
        src = taught[epoch % len(taught)]
        at = src.cuts[(epoch // len(taught)) % len(src.cuts)]
        t0 = time.time()
        view = cache.View(src.data, src.begins, at, piece, src.train_end)
        feats = src.features(view, pairs, src.folder)
        lm.log("epoch %d: %s, piece %d..%d MB (pass %d), features ready in %.0f s" % (
            epoch + 1, src.name, at // cache.MB, (at + piece) // cache.MB,
            (epoch // len(taught)) // len(src.cuts) + 1, time.time() - t0))
        lesson = foreign123.Lesson(view, feats)
        del view
        length = lesson.n // streams
        base = torch.arange(streams)[:, None] * length
        state, t1, start = None, time.time(), done
        for s in range(per_epoch):
            rate = args.lr * min(1.0, (done + 1) / 100) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * done / total)))
            for group in opt.param_groups:
                group["lr"] = rate
            idx = base + s * steps + torch.arange(steps)[None, :]
            ll, _, state = foreign123.read(model, lesson, idx, state, True)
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
        lesson = feats = None
        bits = valid_bits()
        line(epoch + 1, bits)
        best = lm.keep_best(model, best, epoch, sum(bits[t] for t in teach) / len(teach))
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
                        share=False, foreign=taught[0].foreign_folder, orders=foreign123.ORDERS, pairs=pairs,
                        cache=taught[0].folder, test="standard"), args.keep + ".new")
        os.replace(args.keep + ".new", args.keep)
    out = []
    for s in sources:
        r = foreign123.evaluate_stream(model, s.lesson, True)
        out.append(r["bits"])
        if s.mask is not None:
            lm.log("valid of %s without the long copies (%.2f %% of valid): %.4f bits" % (
                s.name, 100 * s.mask.float().mean().item(), -r["ll"][~s.mask].mean().item() / math.log(2)))
    lm.log("RESULT more140 %s foreign-s%d-depth%d-dm-%d-e%d%s%s weights %d valid %s minutes %.1f" % (
        "+".join(s.name for s in taught), args.size, args.depth, args.hidden, args.epochs,
        "-small" if args.small else "", ("-from-" + os.path.basename(args.init)) if args.init else "",
        lm.weights(model), ", ".join("of %s %.4f" % (s.name, b) for s, b in zip(sources, out)),
        earlier + (time.time() - began) / 60))
    if args.point and os.path.exists(args.point):
        os.remove(args.point)


if __name__ == "__main__":
    main()
