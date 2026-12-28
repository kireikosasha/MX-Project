"""Stage 190: are two readings of a text the same?

    states   the kept states of the cell (states144.py) of a long reading and of a short one of the same text: the
             bytes of the short reading (but its last ones, where a word may be cut) are the first bytes of the long
             one; the states at the same places are compared number by number, as they are kept (float16)
    answers  the answers of the reader (span177.py read) on the two readings, question by question
"""
import argparse
import json
import os

import numpy as np


def states(args):
    get = lambda folder, name, **kw: np.load(os.path.join(folder, name + ".npy"), **kw)
    xs, xl = get(args.short, "x"), get(args.long, "x", mmap_mode="r")
    n = len(xs)
    assert n <= len(xl) and np.array_equal(xs, np.asarray(xl[:n])), "the short text is not the head of the long one"
    cut = n - args.margin
    assert cut > 0
    assert np.array_equal(get(args.short, "doc")[:cut], np.asarray(get(args.long, "doc", mmap_mode="r")[:cut]))
    rs, rl = get(args.short, "row")[:cut], np.asarray(get(args.long, "row", mmap_mode="r")[:cut])
    both = (rs >= 0) & (rl >= 0)
    one = int(((rs >= 0) != (rl >= 0)).sum())
    a = np.asarray(get(args.short, "table", mmap_mode="r")[rs[both]])
    b = np.asarray(get(args.long, "table", mmap_mode="r")[rl[both]])
    assert a.shape == b.shape and a.dtype == b.dtype == np.float16
    equal = a == b
    d = np.abs(a.astype(np.float32) - b.astype(np.float32))
    ls, ll = get(args.short, "ll")[:cut], np.asarray(get(args.long, "ll", mmap_mode="r")[:cut])
    out = dict(bytes=int(n), compared=int(cut), states=int(both.sum()), one=one, numbers=int(equal.size),
               equal=int(equal.sum()), whole=int(equal.all(1).sum()), greatest=float(d.max()) if d.size else 0.0,
               mean=float(d.mean()) if d.size else 0.0, ll=float(np.abs(ls - ll).max()),
               bits_short=float(-ls.mean() / np.log(2)), bits_long=float(-ll.mean() / np.log(2)))
    print("SAME190 states %s: %d bytes of the short reading, the first %d compared with the long one; %d states at "
          "the same places (%d places are kept by one reading only)" % (
              args.name, out["bytes"], out["compared"], out["states"], out["one"]))
    print("SAME190 states %s: %d of %d numbers are the same as kept (%.4f %%), %d of %d states are the same whole; "
          "the greatest difference of a number %.6f, the mean %.2e" % (
              args.name, out["equal"], out["numbers"], 100.0 * out["equal"] / max(out["numbers"], 1), out["whole"],
              out["states"], out["greatest"], out["mean"]))
    print("SAME190 states %s: the log-probability of a byte differs by %.2e at most; the cell reads these bytes at "
          "%.6f bits (short) and %.6f bits (long)" % (args.name, out["ll"], out["bits_short"], out["bits_long"]))
    json.dump(out, open(args.out, "w"), indent=1)


def answers(args):
    rows = lambda path: {r["uuid"]: r for r in map(json.loads, open(path))}
    a, b = rows(args.a), rows(args.b)
    assert b and set(b) <= set(a), "a question of the short reading is not in the long one"
    same = [u for u in b if a[u]["answer"] == b[u]["answer"]]
    place = [u for u in same if (a[u].get("first"), a[u].get("last")) == (b[u].get("first"), b[u].get("last"))]
    d = [abs(a[u]["logp"] - b[u]["logp"]) for u in same]
    other = [u for u in b if u not in set(same)]
    out = dict(questions=len(b), same=len(same), place=len(place), logp=max(d) if d else 0.0,
               other=[dict(uuid=u, long=a[u]["answer"], short=b[u]["answer"]) for u in other[:20]])
    print("SAME190 answers %s: the same answer at %d of %d questions (%.1f %%), at the same words of the page at %d; "
          "the logarithm of the share of the answer differs by %.4f at most" % (
              args.name, out["same"], out["questions"], 100.0 * out["same"] / out["questions"], out["place"],
              out["logp"]))
    for o in out["other"]:
        print("  %s: long %r, short %r" % (o["uuid"], o["long"][:60], o["short"][:60]))
    json.dump(out, open(args.out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    s = sub.add_parser("states")
    s.add_argument("--long", required=True)
    s.add_argument("--short", required=True)
    s.add_argument("--margin", type=int, default=256, help="the last bytes of the short reading are left out")
    a = sub.add_parser("answers")
    a.add_argument("--a", required=True, help="the answers on the long reading")
    a.add_argument("--b", required=True, help="the answers on the short reading: its questions are compared")
    for p in (s, a):
        p.add_argument("--name", required=True)
        p.add_argument("--out", required=True)
    args = ap.parse_args()
    dict(states=states, answers=answers)[args.what](args)


if __name__ == "__main__":
    main()
