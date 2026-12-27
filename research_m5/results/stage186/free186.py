"""Stage 186: what the reader `blind` needs of a text, kept with no pointer.

span175.py collect asks the two pointers (first5 and shuf5, taught on the states of the cell dm-256) at every answer
and keeps what they give.  The reader `blind` of stage 177 gets none of it: zeros stand in the place of what the
first reading asked with and of the weights the two readings gave the words.  What it does read of the kept file --
the words of the page, the numbers of the search of the page (point146.search: they are counted from the words, not
by a pointer), the runs of words that are the answer -- no pointer makes.  This program keeps the same file with no
pointer, so the device can stand on a cell of any width.

    python free186.py collect --counts word-counts.npz --states STATES --probes PROBES --out cache.npz
        the file span177.py teach and read take (--blind); the search as the pointers of the device had it:
        --prefix --relative
    python free186.py same --cache A.npz --with B.npz
        the check: everything `blind` reads is the same in the file kept with the pointers (B) and without (A)
    python free186.py agree --answers A.jsonl --with B.jsonl
        the check: the answers are the same
"""
import argparse
import collections
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage175"))
import span175 as S  # noqa: E402  (it puts the stages of the pointer on the path)

P, CANDS, log = S.P, S.CANDS, S.log
READ = ("pts", "nw", "n", "feats", "tb", "ti", "tj", "uuid", "cond", "part", "at", "longest")  # what blind reads


def collect(args):
    points = S.states144.load(args.states)
    words = P.Words(points, P.counts_of(args.counts))
    with open(args.probes) as fh:
        probes = sorted(map(json.loads, fh), key=lambda p: p["at"])
    where = {int(a): i for i, a in enumerate(points.at)}
    pts_all = np.array([where[p["at"]] for p in probes], dtype=np.int64)
    assert (np.diff(pts_all) > 0).all(), "two answers stand at one place"
    x = np.asarray(points.x).tobytes()
    starts = points.at[points.words]
    keep = collections.defaultdict(list)
    for s in range(0, len(probes), args.batch):
        pts = pts_all[s:s + args.batch]
        lo, _, which, there, _, _ = points.candidates(pts)
        feats = P.search(points, words, pts, args.prefix, args.relative)
        n = there.sum(1)
        assert (there == (np.arange(CANDS)[None, :] < n[:, None])).all(), "the candidates are not the last words"
        nw = points.before[pts]
        assert ((which + lo)[:, 0] == nw - 1)[n > 0].all()
        for b, p in enumerate(probes[s:s + args.batch]):
            a0, a1 = p["at"], p["at"] + p["length"]
            assert x[a0:a1] == p["obj"].encode(), "the answer does not stand where the probes say"
            f = int(nw[b] - n[b])  # the first candidate, as a word of the text
            got = S.runs_of(points, starts, x, int(starts[f]) if n[b] else a0, a0, x[a0:a1], f, int(nw[b]),
                            args.longest)
            for i, j in got:
                keep["tb"].append(s + b)
                keep["ti"].append(i - f)
                keep["tj"].append(j - f)
        keep["pts"].append(pts)
        keep["nw"].append(nw)
        keep["n"].append(n)
        keep["feats"].append(feats.numpy().astype(np.float16))
    cache = {k: np.concatenate(v) for k, v in keep.items() if k not in ("tb", "ti", "tj")}
    for k in ("tb", "ti", "tj"):
        cache[k] = np.array(keep[k], dtype=np.int64)
    # what the pointers gave: nothing.  blind puts zeros there by itself; the file keeps the shapes
    cache["one"] = np.zeros((len(probes), CANDS), dtype=np.float32)
    cache["two"] = np.zeros((len(probes), CANDS), dtype=np.float32)
    cache["asked"] = np.zeros((len(probes), args.dim), dtype=np.float32)
    for k in ("none1", "none2", "judge"):
        cache[k] = np.full(len(probes), np.nan, dtype=np.float32)
    for k in ("uuid", "cond", "part"):
        cache[k] = np.array([str(p.get(k, "")) for p in probes])
    cache["at"] = np.array([p["at"] for p in probes], dtype=np.int64)
    cache["longest"] = np.int64(args.longest)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(args.out, **cache)
    reach = len(np.unique(cache["tb"]))
    log("FREE186 collect %s: %d answers, the answer is a run of at most %d words among the candidates at %d of them "
        "(%.1f %%), %d runs; a page gives %.0f candidates on average; %d numbers of the search a word, the states "
        "of the cell are %d wide; no pointer is asked: %s" % (
            os.path.basename(args.states.rstrip("/")), len(probes), args.longest, reach,
            100.0 * reach / max(len(probes), 1), len(cache["tb"]), cache["n"].mean(), cache["feats"].shape[-1],
            points.table.shape[1], args.out))


def same(args):
    a, b = S.load(args.cache), S.load(args.other)
    bad = []
    for k in READ:
        if k not in a or k not in b:
            bad.append("%s is not kept" % k)
        elif a[k].shape != b[k].shape:
            bad.append("%s: %s against %s" % (k, a[k].shape, b[k].shape))
        elif not np.array_equal(a[k], b[k]):
            bad.append("%s differs at %d places of %d" % (k, int((a[k] != b[k]).sum()), a[k].size))
    for k in ("one", "two", "asked"):  # the shapes the reader is built by
        if a[k].shape != b[k].shape:
            bad.append("the shape of %s: %s against %s" % (k, a[k].shape, b[k].shape))
    if bad:
        log("FREE186 same: NOT the same: " + "; ".join(bad))
        sys.exit(1)
    log("FREE186 same: everything blind reads (%s) is the same with the pointers and without, %d answers, %d runs" % (
        ", ".join(READ), len(a["n"]), len(a["tb"])))


def agree(args):
    def answers(path):
        with open(path) as fh:
            return {(r["uuid"], r["cond"]): r["answer"] for r in map(json.loads, fh)}
    a, b = answers(args.answers), answers(args.other)
    both = sorted(set(a) & set(b))
    hit = sum(a[k] == b[k] for k in both)
    log("FREE186 agree: the same answer at %d of %d questions (%d and %d answers in the files)" % (
        hit, len(both), len(a), len(b)))
    if not both or hit != len(both) or len(both) != len(b):
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--counts", required=True)
    c.add_argument("--states", required=True, help="the kept states of the cell on the text")
    c.add_argument("--probes", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--prefix", action="store_true", help="the search also matches words by their first bytes")
    c.add_argument("--relative", action="store_true", help="and tells a word how it stands against the best one")
    c.add_argument("--dim", type=int, default=128,
                   help="the width of what a pointer asks with (zeros here): 128, as the pointers of the device")
    c.add_argument("--longest", type=int, default=16)
    c.add_argument("--batch", type=int, default=64)
    s = sub.add_parser("same")
    s.add_argument("--cache", required=True)
    s.add_argument("--with", dest="other", required=True)
    g = sub.add_parser("agree")
    g.add_argument("--answers", required=True)
    g.add_argument("--with", dest="other", required=True)
    args = ap.parse_args()
    {"collect": collect, "same": same, "agree": agree}[args.what](args)


if __name__ == "__main__":
    main()
