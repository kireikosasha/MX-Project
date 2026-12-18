"""Stage 115: dynamic evaluation of a kept cell (rotate115.py --keep): the network goes on learning while it reads.

The text is read as one stream, in pieces of 128 bytes, the state carried over as in training.  Each piece is
first scored with the weights as they are, and only then is one step taken on its own loss (scoring first, so
nothing of a byte is seen before it is scored).  The step is that of Adam with fresh moments (--rule adam) or of
plain SGD (--rule sgd), gradients clipped at 1 as in training.  All the weights learn: the LSTM, the output, the
lift of the guesses, the gate.  The memories do not change: they are counted, not learned.

--rate 0 reads the same stream without learning (the reference).  Bits are given for the whole text and for its
two halves; a rate is chosen on the first half and judged on the second (README, stage 115).

    python dyneval115.py --keep data/models/NAME.keep --enwik8 PATH --split valid --rule adam --rate 1e-4
"""
import argparse
import math
import os
import sys
import time

import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage114"))
import attend115  # noqa: E402
import cache114 as cache  # noqa: E402
import second114  # noqa: E402
from cache114 import lm  # noqa: E402

STEPS = 128


def load(path):
    k = torch.load(path, weights_only=False)
    closers = [p[1] for p in k["pairs"]]
    if k["attend"]:
        model = attend115.Reader(k["hidden"], closers=closers, experts=lm.EXPERTS, signals=lm.SIGNALS,
                                 span=k["span"], width=k["width"])
    else:
        model = second114.Reader(k["hidden"], closers=closers, experts=lm.EXPERTS, signals=lm.SIGNALS)
    model.load_state_dict(k["model"])
    return model, k


def dynamic(model, lesson, rule, rate, upto=None, log_every=0):
    """Log-likelihood of every byte of the lesson, read as one stream, learning after each piece."""
    n = lesson.n if upto is None else min(upto, lesson.n)
    ll_all = torch.zeros(n)
    opt = None
    if rate > 0:
        opt = (torch.optim.Adam if rule == "adam" else torch.optim.SGD)(model.parameters(), lr=rate)
    model.train()
    state, t0 = None, time.time()
    for s in range(0, n, STEPS):
        idx = torch.arange(s, min(s + STEPS, n))[None, :]
        if opt is None:
            with torch.no_grad():
                ll, _, state = second114.read(model, lesson, idx, state)
        else:
            ll, _, state = second114.read(model, lesson, idx, state)
            loss = -ll.mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        state = tuple(v.detach() for v in state)
        ll_all[idx[0]] = ll.detach()[0]
        if log_every and (s // STEPS) % log_every == 0 and s:
            lm.log("  %d bytes  bits so far %.4f  %.0f bytes a second" % (
                s, -ll_all[:s].mean().item() / math.log(2), s / (time.time() - t0)))
    return ll_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", required=True)
    ap.add_argument("--enwik8", required=True)
    ap.add_argument("--split", choices=("valid", "test"), default="valid")
    ap.add_argument("--rule", choices=("adam", "sgd"), default="adam")
    ap.add_argument("--rate", type=float, nargs="+", default=[0.0])
    ap.add_argument("--half", action="store_true", help="read only the first half (to choose a rate)")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    data = open(args.enwik8, "rb").read()
    model, k = load(args.keep)
    _, valid, test = cache.layout(data, k["test"])
    lo, hi = valid if args.split == "valid" else test
    lesson = second114.Lesson(cache.Text(data[lo:hi]), second114.split_features(k["cache"], args.split, k["pairs"]))
    half = lesson.n // 2
    state0 = {n: v.clone() for n, v in model.state_dict().items()}
    for rate in args.rate:
        model.load_state_dict(state0)
        torch.manual_seed(0)
        t0 = time.time()
        ll = dynamic(model, lesson, args.rule, rate, upto=half if args.half else None)
        bits = lambda part: -part.mean().item() / math.log(2)  # noqa: E731
        if args.half:
            lm.log("DYN %s %s %s rate %g  first half %.4f  (%.0f s)" % (
                os.path.basename(args.keep), args.split, args.rule, rate, bits(ll), time.time() - t0))
        else:
            lm.log("DYN %s %s %s rate %g  all %.4f  first half %.4f  second half %.4f  (%.0f s)" % (
                os.path.basename(args.keep), args.split, args.rule, rate, bits(ll), bits(ll[:half]), bits(ll[half:]),
                time.time() - t0))


if __name__ == "__main__":
    main()
