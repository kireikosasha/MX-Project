"""Stage 201: is the kind of thing a question asks for in the vectors of words counted from the library?

The look after stage 199 (kinds199.py) says that on the questions of other people the device names a thing of
another kind -- a date where a place is asked.  Here a small judge reads the question alone and says the kind of the
answer people gave: a number or a date, a name, a common word (kinds199.thing).  It is taught on the questions of
the school of SQuAD (train-v1.1.json) and asked the questions of the five sets of stage 188.  What it knows of a
word is one of:

    school   a vector taught with the judge, for the words the school questions hold 5 times and more;
    counted  the same and a vector counted from the library with no teaching: how often each of the commonest words
             stands one or two words before the word and after it, as pointwise mutual information, cut to its
             best directions (a decomposition of the counted table; trial151/vectors.py, here over a text of any
             size in pieces);
    given    the same and a vector given from outside (GloVe: taught on 6 milliard words).

    python kind201.py vectors --text enwik9 --sizes 90 900 --out DIR [--chunk 90] [--dim 100]
    python kind201.py judge --name NAME [--vectors FILE.npz] --school train-v1.1.json --text T1 T2 --probes P1 P2
                            --gold gold.json --parts dev test --out FILE.json [--some N] [--epochs 4] [--seeds 3]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
for folder in ("stage146", "stage199"):
    sys.path.insert(0, os.path.join(HERE, "..", folder))
import point146 as P  # noqa: E402
from point146 import IS_WORD, MAXLEN  # noqa: E402
from kinds199 import OPEN, thing  # noqa: E402

MB = 10 ** 6
KINDS = ("number", "name", "common")
LONGEST = 40  # the words of a question the judge reads


def log(s):
    print(time.strftime("%H:%M:%S ") + s, flush=True)


def words_of(x):
    w = IS_WORD[x]
    at = np.flatnonzero(w & ~np.concatenate([[False], w[:-1]]))
    stops = np.concatenate([np.flatnonzero(~w), [len(x)]])
    run = stops[np.searchsorted(stops, at)] - at
    keep = run <= MAXLEN
    return at[keep], run[keep]


# ---------------------------------------------------------------------------------------------- the counted vectors
def counted(chunks, args, out):
    """The vectors of the words of the pieces of a text (the ids of its words, piece by piece)."""
    t0 = time.time()
    uniq, inv = np.unique(np.concatenate([np.unique(c) for c in chunks]), return_inverse=True)
    cnt, at = np.zeros(len(uniq), np.int64), 0
    for c in chunks:
        u, n = np.unique(c, return_counts=True)
        cnt += np.bincount(inv[at:at + len(u)], n, len(uniq)).astype(np.int64)
        at += len(u)
    order = np.argsort(-cnt, kind="stable")
    rank = np.empty(len(uniq), np.int64)
    rank[order] = np.arange(len(uniq))  # 0 for the commonest word
    rows = int((cnt >= args.least).sum())  # the words that get a vector: ranks 0..rows-1
    C = min(args.contexts, len(uniq))
    key_all, n_all = np.zeros(0, np.int64), np.zeros(0, np.int64)
    for c in chunks:
        tok = rank[np.searchsorted(uniq, c)]
        keys = []
        for off in (1, 2):
            a, b = tok[off:], tok[:-off]  # b stands off words before a
            for word, ctx, side in ((a, b, 0), (b, a, 1)):  # the word before; the word after
                ok = (word < rows) & (ctx < C)
                keys.append(word[ok] * (2 * C) + ctx[ok] + side * C)
        key, n = np.unique(np.concatenate(keys), return_counts=True)
        del keys, tok
        both = np.union1d(key_all, key)  # the pairs counted so far and the pairs of the piece, sorted
        total = np.zeros(len(both), np.int64)
        total[np.searchsorted(both, key_all)] += n_all
        total[np.searchsorted(both, key)] += n
        key_all, n_all = both, total
        del both, total, key, n
    r, c = key_all // (2 * C), key_all % (2 * C)
    n = n_all.astype(np.float64)
    rs = np.bincount(r, n, rows)
    cs = np.bincount(c, n, 2 * C) ** args.smooth  # a common context counts for less than its share
    pmi = np.log(n / rs[r] / (cs[c] / cs.sum()))
    keep = (pmi > 0) & (n >= args.pair_least)
    pairs = len(key_all)
    r, c, v = r[keep], c[keep], pmi[keep].astype(np.float32)
    torch.manual_seed(args.seed)
    m = torch.sparse_coo_tensor(torch.from_numpy(np.stack([r, c])), torch.from_numpy(v), (rows, 2 * C)).coalesce()
    u, s, _ = torch.svd_lowrank(m, q=args.dim + 16, niter=args.rounds)  # a decomposition, nothing is taught
    vec = u[:, :args.dim] * s[:args.dim].sqrt()[None, :]
    vec = vec / vec.norm(dim=1, keepdim=True).clamp_min(1e-6)
    np.savez(out + ".new.npz", ids=uniq[order[:rows]], cnt=cnt[order[:rows]], vec=vec.numpy().astype(np.float16))
    os.replace(out + ".new.npz", out)
    log("KIND201 vectors: %d words, %d different; %d get a vector of %d numbers (seen %d times and more), %d "
        "contexts; %d pairs counted, %d of them more often than chance: %s, %d MB (%.0f s)" % (
            sum(len(c) for c in chunks), len(uniq), rows, args.dim, args.least, C, pairs, len(r), out,
            os.path.getsize(out) // MB, time.time() - t0))


def vectors(args):
    sizes = sorted(args.sizes)
    assert all(size % args.chunk == 0 for size in sizes), "a size is so many whole pieces"
    os.makedirs(args.out, exist_ok=True)
    chunks, t0 = [], time.time()
    with open(args.text, "rb") as fh:
        for _ in range(sizes[-1] // args.chunk):
            x = np.frombuffer(fh.read(args.chunk * MB), dtype=np.uint8)
            assert len(x) == args.chunk * MB, "the text is shorter than %d MB" % sizes[-1]
            at, run = words_of(x)
            chunks.append(P.word_ids(x, at, run))
    log("KIND201 vectors: the first %d MB of %s are words (%.0f s)" % (sizes[-1], args.text, time.time() - t0))
    for size in sizes:
        counted(chunks[:size // args.chunk], args, os.path.join(args.out, "counted-%05d.npz" % size))


# -------------------------------------------------------------------------------------------------------- the judge
def ids_of(texts):
    """The ids of the words of every string (at most LONGEST of each), as point146 gives them."""
    x = np.frombuffer(("\n".join(t.replace("\n", " ") for t in texts) + "\n").encode("utf-8", "replace"),
                      dtype=np.uint8)
    at, run = words_of(x)
    ids = P.word_ids(x, at, run)
    line = np.searchsorted(np.flatnonzero(x == 10), at)  # the string a word stands in
    assert line.max(initial=0) < len(texts)
    edges = np.searchsorted(line, np.arange(len(texts) + 1))
    return [ids[edges[i]:edges[i + 1]][:LONGEST] for i in range(len(texts))]


def school_of(path):
    """The questions of the school and the kind of the first answer of each."""
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)["data"]
    qs, kinds = [], []
    for article in data:
        for par in article["paragraphs"]:
            for qa in par["qas"]:
                if qa["answers"] and qa["question"].strip():
                    qs.append(" ".join(qa["question"].split()))
                    kinds.append(KINDS.index(thing(qa["answers"][0]["text"])))
    return qs, np.array(kinds)


def asked_of(args):
    """The questions of the sets of stage 188: uuid, set, part, question, the kind of the first answer people gave."""
    with open(args.gold) as fh:
        gold = json.load(fh)
    out = []
    for path, probes in zip(args.text, args.probes):
        with open(probes) as fh:
            rows = [json.loads(line) for line in fh]
        with open(path, "rb") as text:
            for p in rows:
                if p["part"] not in args.parts:
                    continue
                back = min(p["at"], 60000)
                text.seek(args.window + p["at"] - back)
                before = text.read(back).decode("utf-8", "replace")
                question = before[before.rfind(OPEN) + len(OPEN):].rpartition("\n\n")[2].strip()
                out.append(dict(uuid=p["uuid"], set=p["relation"], part=p["part"], question=question,
                                kind=KINDS.index(thing(gold[p["uuid"]][0]))))
    return out


class Judge(nn.Module):
    def __init__(self, words, vec, dim=64, hidden=128, drop=0.2):
        super().__init__()
        self.own = nn.Embedding(words + 1, dim, padding_idx=0)  # 0: a word the school does not hold
        self.vec = None
        wide = dim + 2
        if vec is not None:  # row 0: a word with no vector
            self.vec = nn.Embedding.from_pretrained(torch.cat([torch.zeros(1, vec.shape[1]), vec]), freeze=True)
            wide += vec.shape[1]
        self.inp = nn.Linear(wide, hidden)
        self.att = nn.Linear(hidden, 1)
        self.out = nn.Linear(2 * hidden, len(KINDS))
        self.drop = nn.Dropout(drop)

    def forward(self, own, row, mask):
        x = [self.own(own), (own > 0).float()[..., None], (row > 0).float()[..., None]]
        if self.vec is not None:
            x.append(self.vec(row))
        h = torch.tanh(self.inp(self.drop(torch.cat(x, -1))))
        a = self.att(h).squeeze(-1).masked_fill(~mask, float("-inf")).softmax(-1)
        return self.out(torch.cat([(a[..., None] * h).sum(1), h[:, 0]], -1))


def table_of(ids, known, rows_of):
    """own (the number of the word in the school, 0: none), row (its vector, 0: none), mask."""
    n = len(ids)
    own = np.zeros((n, LONGEST), np.int64)
    row = np.zeros((n, LONGEST), np.int64)
    mask = np.zeros((n, LONGEST), bool)
    for i, w in enumerate(ids):
        m = len(w)
        if not m:
            mask[i, 0] = True  # a question with no word is read as one unknown word
            continue
        mask[i, :m] = True
        at = np.searchsorted(known, w)
        hit = (at < len(known)) & (known[np.minimum(at, len(known) - 1)] == w)
        own[i, :m] = np.where(hit, at + 1, 0)
        if rows_of is not None:
            at = np.searchsorted(rows_of[0], w)
            hit = (at < len(rows_of[0])) & (rows_of[0][np.minimum(at, len(rows_of[0]) - 1)] == w)
            row[i, :m] = np.where(hit, rows_of[1][np.minimum(at, len(rows_of[0]) - 1)] + 1, 0)
    return tuple(torch.from_numpy(a) for a in (own, row, mask))


def judge(args):
    t0 = time.time()
    qs, kinds = school_of(args.school)
    if args.some:
        qs, kinds = qs[:args.some], kinds[:args.some]
    held = np.arange(len(qs)) % 20 == 19  # every twentieth question of the school is not taught: a check at home
    asked = asked_of(args)
    ids = ids_of(qs)
    seen, cnt = np.unique(np.concatenate([w for w, h in zip(ids, held) if not h]), return_counts=True)
    known = seen[cnt >= args.least]  # sorted
    vec, rows_of = None, None
    if args.vectors:
        k = np.load(args.vectors)
        order = np.argsort(k["ids"], kind="stable")
        rows_of = (k["ids"][order], order)
        vec = torch.from_numpy(k["vec"].astype(np.float32))
        vec = vec / vec.norm(dim=1, keepdim=True).clamp_min(1e-6)
    school = table_of(ids, known, rows_of)
    other = table_of(ids_of([a["question"] for a in asked]), known, rows_of)
    y = torch.from_numpy(kinds)
    teach, home = torch.from_numpy(np.flatnonzero(~held)), torch.from_numpy(np.flatnonzero(held))
    with_vec = float(school[1][school[2]].gt(0).float().mean()) if rows_of else 0.0
    with_vec_other = float(other[1][other[2]].gt(0).float().mean()) if rows_of else 0.0
    log("KIND201 judge %s: %d questions of the school are taught, %d are kept for a check; %d words of the school "
        "(seen %d times and more); %s; %d questions of other people (%s); %d epochs, %d seeds" % (
            args.name, len(teach), len(home), len(known), args.least,
            "a word has a vector at %.1f %% of the places in the school, at %.1f %% in the questions of other "
            "people (%s, %d numbers)" % (100 * with_vec, 100 * with_vec_other, os.path.basename(args.vectors),
                                         vec.shape[1]) if rows_of else "no vectors from outside",
            len(asked), " and ".join(args.parts), args.epochs, args.seeds))
    result = dict(name=args.name, vectors=os.path.basename(args.vectors) if args.vectors else None, seeds=[],
                  asked=[dict(uuid=a["uuid"], set=a["set"], part=a["part"], kind=a["kind"]) for a in asked])
    for seed in range(args.seeds):
        torch.manual_seed(seed)
        model = Judge(len(known), vec)
        opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)
        for epoch in range(args.epochs):
            model.train()
            perm = teach[torch.randperm(len(teach))]
            for s in range(0, len(perm), args.batch):
                sel = perm[s:s + args.batch]
                loss = nn.functional.cross_entropy(model(*(t[sel] for t in school)), y[sel])
                opt.zero_grad()
                loss.backward()
                opt.step()
        model.eval()
        with torch.no_grad():
            at_home = float((model(*(t[home] for t in school)).argmax(1) == y[home]).float().mean())
            said = torch.cat([model(*(t[s:s + 1024] for t in other)).argmax(1) for s in range(0, len(asked), 1024)])
        said = said.numpy().tolist()
        right = sum(int(a["kind"] == k) for a, k in zip(asked, said))
        result["seeds"].append(dict(seed=seed, home=100 * at_home, said=said))
        log("KIND201 judge %s, seed %d: the kind is right at %.1f %% of the questions of the school kept for the "
            "check and at %.1f %% of the %d questions of other people (%.0f s)" % (
                args.name, seed, 100 * at_home, 100 * right / max(len(asked), 1), len(asked), time.time() - t0))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out + ".new", "w") as fh:
        json.dump(result, fh)
    os.replace(args.out + ".new", args.out)
    log("KIND201 judge %s done: %s" % (args.name, args.out))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    v = sub.add_parser("vectors")
    v.add_argument("--text", required=True, help="the library: enwik9")
    v.add_argument("--sizes", type=int, nargs="+", required=True, help="MB of the library, each a vector file")
    v.add_argument("--out", required=True, help="the folder of counted-SIZE.npz")
    v.add_argument("--chunk", type=int, default=90, help="MB a piece")
    v.add_argument("--contexts", type=int, default=30000)
    v.add_argument("--dim", type=int, default=100)
    v.add_argument("--least", type=int, default=5, help="a word seen fewer times gets no vector")
    v.add_argument("--pair-least", type=int, default=2, help="a pair seen fewer times is not counted")
    v.add_argument("--smooth", type=float, default=0.75)
    v.add_argument("--rounds", type=int, default=2, help="the rounds of the decomposition")
    v.add_argument("--seed", type=int, default=0)
    j = sub.add_parser("judge")
    j.add_argument("--name", required=True)
    j.add_argument("--vectors", default="", help="ids, vec of words (counted here, or GloVe of trial154)")
    j.add_argument("--school", required=True, help="train-v1.1.json")
    j.add_argument("--text", nargs=2, required=True, help="the two texts of stage 188")
    j.add_argument("--probes", nargs=2, required=True)
    j.add_argument("--gold", required=True)
    j.add_argument("--parts", nargs="+", default=["dev"], choices=("dev", "test"))
    j.add_argument("--out", required=True)
    j.add_argument("--some", type=int, default=0, help="a trial: only the first so many questions of the school")
    j.add_argument("--least", type=int, default=5, help="a word of the school seen fewer times is not known")
    j.add_argument("--epochs", type=int, default=4)
    j.add_argument("--seeds", type=int, default=3)
    j.add_argument("--batch", type=int, default=256)
    j.add_argument("--lr", type=float, default=1e-3)
    j.add_argument("--window", type=int, default=95_000_000, help="where the pages begin in a text")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    vectors(args) if args.what == "vectors" else judge(args)


if __name__ == "__main__":
    main()
