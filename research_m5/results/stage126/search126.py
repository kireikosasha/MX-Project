"""Stage 126, a probe before any network: search.  Does the cell read better when, for the article it reads, it also
looks at the articles of a library that are most like it?

The cell already has three memories that need no weights: of its own 90 MB (counted over all of it), of the article it
reads (the byte after the last same place of this article) and, since stage 123, of 900 MB of foreign text (counted
over all of it).  The counted memories answer "what follows these bytes anywhere"; the article memory answers "what
followed them here".  Search sits between: "what follows them in the articles about the same thing".

  * The query is the set of words (4 and more letters or digits, ASCII lower case) of the article read so far, its
    title first; a word met in more than 2 % of the documents of the library is not looked for.  A document of the
    library scores the sum of log(documents / documents with the word) over the words of the query that it has
    (tf-idf without the tf).  The found documents are the K of highest score (K = 8 for the rule; 2 and 32 for the
    curve); they are found again at the start of each article, after its title and every 512 bytes, from the words
    that end before that place: nothing of what is predicted is seen.
  * The first 32 KB of each found document, one after another, are counted as a small memory with contexts of the
    last 4, 6, 8, 12, 16, 24 and 32 bytes, blended as in PPM (stage 115) and mixed with the kept cell as in stages 115,
    121 and 122: p = (1 - lambda) p_cell + lambda p_found, lambda for each bucket (the highest order whose context was
    seen) chosen on the first half of valid, judged on the second half.
  * Libraries: the foreign text of stage 123 (enwik9 beyond its first 100 MB, outside the rules of enwik8) and the
    cell's own training text (enwik8 0..90 MB, within the rules; the document that runs on into valid is left out).
  * Control: the same number of documents, found the same way but for another article of valid (the one half the
    list of articles away, its documents at its end): as much text of the same kind and size, without the likeness.

Only the words that valid has are indexed (a word never asked for is never needed).  The rule is in README (stage 126).

    python search126.py --enwik8 PATH/enwik8 --enwik9 PATH/enwik9 --bytes A.keep B.keep --foreign C.keep D.keep
"""
import argparse
import math
import os
import re
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
for stage in ("stage123", "stage116", "stage115", "stage114"):
    sys.path.insert(0, os.path.join(HERE, "..", stage))
import cache114 as cache  # noqa: E402
import foreign123  # noqa: E402
import probe115  # noqa: E402
import probe115w  # noqa: E402
import slow116  # noqa: E402
from cache114 import lm  # noqa: E402

U = np.uint64
MB = 10 ** 6
ORDERS = (4, 6, 8, 12, 16, 24, 32)
WORD = re.compile(rb"[0-9a-z\x80-\xff]{4,}")
KS = (2, 8, 32)
K_RULE = 8
REFRESH = 512
COMMON = 0.02
CAP = 32 * 1024
GAP = np.zeros(33, np.uint8)
CHUNK = 45 * MB
log = probe115w.log


def articles_of(data, lo, hi):
    """(start, end) of every article that has bytes in valid, the first one from its own start."""
    starts = cache.doc_starts(data[:hi])
    first = int(starts[starts <= lo][-1])
    s = [first] + [int(v) for v in starts[(starts > lo) & (starts < hi)]]
    return list(zip(s, s[1:] + [hi]))


def words_of(raw):
    """(word, offset of its end) of a piece of text."""
    return [(m.group(), m.end()) for m in WORD.finditer(raw.lower())]


class Library:
    """Documents (offset, length) of a text and the documents that have each word of the query vocabulary."""

    def __init__(self, name, read, a, b, vocab, skip_at=-1):
        t0 = time.time()
        self.name, self.read = name, read
        offs, lens, pw, pd = [], [], [], []
        pos = a
        while pos < b:
            raw = read(pos, min(pos + CHUNK, b))
            if pos + len(raw) < b:
                cut = raw.rfind(b"\n  <page>")
                if cut > 0:
                    raw = raw[:cut + 1]
            begins = cache.doc_starts(raw)
            ends = list(begins[1:]) + [len(raw)]
            low = raw.lower()
            for s, e in zip(begins, ends):
                if pos + s == skip_at:
                    continue
                d = len(offs)
                offs.append(pos + int(s))
                lens.append(int(e - s))
                ids = {vocab[w] for w in WORD.findall(low, int(s), int(e)) if w in vocab}
                if ids:
                    pw.append(np.fromiter(ids, np.int32, len(ids)))
                    pd.append(np.full(len(ids), d, np.int32))
            pos += len(raw)
        self.offs, self.lens = np.array(offs, np.int64), np.array(lens, np.int64)
        self.n = len(offs)
        w, d = np.concatenate(pw), np.concatenate(pd)
        order = np.argsort(w, kind="stable")
        self.docs = d[order]
        df = np.bincount(w, minlength=len(vocab))
        self.ptr = np.concatenate([[0], np.cumsum(df)])
        self.idf = np.where((df > 0) & (df <= COMMON * self.n), np.log(self.n / np.maximum(df, 1)), 0.0)
        log("  library %s: %d documents, %d MB, %d (word, document) pairs; %d of %d query words found, %d of them "
            "rarer than %.0f %% of documents (%.0f s)" % (
                name, self.n, (b - a) // MB, len(w), int((df > 0).sum()), len(vocab), int((self.idf > 0).sum()),
                100 * COMMON, time.time() - t0))

    def text(self, docs):
        parts = [GAP]
        for d in docs:
            o = int(self.offs[d])
            parts += [np.frombuffer(self.read(o, o + int(min(self.lens[d], CAP))), np.uint8), GAP]
        return np.concatenate(parts)


def found(lib, arts, data, lo, hi, vocab):
    """For each article: the segments (a, b, top documents, best first, up to max(KS)) of valid it reads with them."""
    kmax = max(KS)
    out = []
    for s, e in arts:
        raw = data[s:e]
        ws = words_of(raw)
        title = raw.find(b"</title>")
        points = {max(s, lo)}
        if title >= 0 and lo <= s + title + 8 < e:
            points.add(s + title + 8)
        g = lo + -(-(max(s, lo) - lo) // REFRESH) * REFRESH
        points.update(range(g, e, REFRESH))
        points = sorted(p for p in points if lo <= p < min(e, hi))
        score = np.zeros(lib.n, np.float32)
        seen, j, segs = set(), 0, []
        for i, p in enumerate(points):
            while j < len(ws) and s + ws[j][1] <= p:
                w = vocab.get(ws[j][0], -1)
                j += 1
                if w < 0 or w in seen or lib.idf[w] == 0:
                    continue
                seen.add(w)
                score[lib.docs[lib.ptr[w]:lib.ptr[w + 1]]] += lib.idf[w]
            live = np.flatnonzero(score > 0)
            if len(live) > kmax:
                live = live[np.argpartition(-score[live], kmax)[:kmax]]
            top = tuple(int(d) for d in live[np.argsort(-score[live], kind="stable")])
            segs.append((p, points[i + 1] if i + 1 < len(points) else min(e, hi), top))
        out.append(segs)
    return out


def levels_of(lib, plan, queries, vx, lo):
    """(count of the byte, total, distinct) of each place of valid in its found documents, for each order."""
    n = len(vx)
    lv = [(np.zeros(n, np.int64), np.zeros(n, np.int64), np.zeros(n, np.int64)) for _ in ORDERS]
    last, tables = None, None
    for a, b, docs in plan:
        if not docs:
            continue
        if docs != last:
            t = lib.text(docs)
            tables = []
            for k in ORDERS:
                h = probe115.hash_of(t, k) >> U(8)
                with np.errstate(over="ignore"):
                    run, count = np.unique((h[k:] << U(8)) | t[k:].astype(U), return_counts=True)
                ctx = run >> U(8)
                cedge = np.concatenate([[0], np.flatnonzero(np.diff(ctx)) + 1])
                tables.append((run, count, ctx[cedge], np.add.reduceat(count, cedge),
                               np.diff(np.concatenate([cedge, [len(ctx)]]))))
            last = docs
        i, j = a - lo, b - lo
        for o, k in enumerate(ORDERS):
            run, count, ckeys, total, distinct = tables[o]
            q = queries[k][i:j]
            with np.errstate(over="ignore"):
                qq = (q << U(8)) | vx[i:j].astype(U)
            at = np.searchsorted(run, qq).clip(0, len(run) - 1)
            lv[o][0][i:j] = np.where(run[at] == qq, count[at], 0)
            at = np.searchsorted(ckeys, q).clip(0, len(ckeys) - 1)
            hit = ckeys[at] == q
            lv[o][1][i:j] = np.where(hit, total[at], 0)
            lv[o][2][i:j] = np.where(hit, distinct[at], 0)
    return lv


def cells_of(args, data, lo, hi):
    """Probability of the true byte at each place of valid for each kept cell (name, kind, p)."""
    cells = []
    for kind, paths in (("bytes", args.bytes), ("foreign", args.foreign)):
        for path in paths:
            k = torch.load(path, weights_only=False)
            closers = [p[1] for p in k["pairs"]]
            text = cache.Text(data[lo:hi])
            if kind == "bytes":
                model = slow116.Reader(k["hidden"], closers=closers, experts=lm.EXPERTS, signals=lm.SIGNALS,
                                       slow=k["slow"], size=k["size"])
                feats = slow116.split_features(os.path.join(HERE, "..", "stage116", k["cache"]), "valid", k["pairs"])
                lesson = slow116.Lesson(text, feats)
            else:
                model = foreign123.Reader(k["hidden"], closers=closers, experts=foreign123.EXPERTS,
                                          signals=foreign123.SIGNALS, size=k["size"], depth=k["depth"])
                s123 = os.path.join(HERE, "..", "stage123")
                memory = foreign123.Foreign(os.path.join(s123, k["foreign"]))
                feats = foreign123.split_features(os.path.join(s123, k["cache"]), "valid", k["pairs"], memory, text)
                lesson = foreign123.Lesson(text, feats)
            model.load_state_dict(k["model"])
            model.eval()
            evaluate = slow116.evaluate_stream if kind == "bytes" else foreign123.evaluate_stream
            with torch.no_grad():
                r = evaluate(model, lesson, True)
            cells.append((os.path.basename(path), kind, torch.exp(r["ll"]).double().numpy()))
            log("  cell %s (%s): %.4f bits on valid" % (cells[-1][0], kind, r["bits"]))
            del model, lesson, feats
    return cells


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enwik8", required=True)
    ap.add_argument("--enwik9", required=True)
    ap.add_argument("--bytes", nargs="*", default=[], help="kept cells of stage 116 (bytes)")
    ap.add_argument("--foreign", nargs="*", default=[], help="kept cells of stage 123 (with the foreign memory)")
    ap.add_argument("--mask", default="", help="the places of valid in long copies of the foreign text (mask123.py)")
    ap.add_argument("--foreign-mb", type=int, default=900, help="MB of enwik9 beyond its first 100 MB")
    ap.add_argument("--own-mb", type=int, default=90, help="MB of the training text of enwik8")
    ap.add_argument("--check", type=int, default=0, help="a check of the program: only the first N bytes of valid, "
                                                          "a cell that gives every true byte 0.3")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    t0 = time.time()
    data = open(args.enwik8, "rb").read()
    big = np.memmap(args.enwik9, np.uint8, mode="r")
    assert bytes(big[:1000]) == data[:1000]
    _, (lo, hi), _ = cache.layout(data, "standard")
    cells = cells_of(args, data, lo, hi) if not args.check else []
    if args.check:
        hi = lo + args.check
        cells = [("check", "bytes", np.full(hi - lo, 0.3)), ("check", "foreign", np.full(hi - lo, 0.3))]
    mask = np.load(args.mask)[:hi - lo] if args.mask else None
    x = np.frombuffer(data[:hi], np.uint8)
    vx = x[lo:hi]
    n = hi - lo
    half = n // 2
    queries = {k: probe115.hash_of(x[lo - 64:hi], k)[64:] >> U(8) for k in ORDERS}
    arts = articles_of(data, lo, hi)
    vocab = {}
    for s, e in arts:
        for w, _ in words_of(data[s:e]):
            vocab.setdefault(w, len(vocab))
    log("search126: valid %d bytes, %d articles, %d query words (%.0f s)" % (n, len(arts), len(vocab), time.time() - t0))

    libs = [Library("own", lambda a, b: data[a:b], 0, args.own_mb * MB, vocab, skip_at=arts[0][0]),
            Library("foreign", lambda a, b: bytes(big[a:b]), 100 * MB, (100 + args.foreign_mb) * MB, vocab)]
    results = {}
    for lib in libs:
        plans = found(lib, arts, data, lo, hi, vocab)
        ends = [segs[-1][2] if segs else () for segs in plans]
        m = len(plans)
        variants = [("search K=%d" % k, k, [(a, b, top[:k]) for segs in plans for a, b, top in segs]) for k in KS]
        variants.append(("other K=%d" % K_RULE, K_RULE,
                         [(a, b, ends[(i + m // 2) % m][:K_RULE]) for i, segs in enumerate(plans) for a, b, _ in segs]))
        log("  %s: %d segments; documents found per place %.1f (%.0f s)" % (
            lib.name, sum(len(s) for s in plans), np.mean([len(t) for segs in plans for _, _, t in segs]),
            time.time() - t0))
        for name, k, plan in variants:
            if lib.name == "own" and name.startswith("search") and k != K_RULE:
                continue
            lv = levels_of(lib, plan, queries, vx, lo)
            p_mem, top = probe115w.blend(lv)
            seen = " ".join("%d:%.3f" % (o, (v[1] > 0).mean()) for o, v in zip(ORDERS, lv))
            log("  %s %s: contexts of valid seen in the found text by order %s (%.0f s)" % (
                lib.name, name, seen, time.time() - t0))
            for cname, kind, p_cell in cells:
                before, after, chosen, mixed = probe115w.judge(p_cell, p_mem, top, half)
                gain = 1 - after / before
                clean = ""
                if mask is not None:
                    keep = ~mask[half:]
                    b0 = -np.log2(p_cell[half:][keep]).mean()
                    b1 = -np.log2(mixed[half:][keep]).mean()
                    clean = ", without the long copies %.2f %%" % (100 * (1 - b1 / b0))
                    results.setdefault((lib.name, name, kind, "clean"), []).append(1 - b1 / b0)
                results.setdefault((lib.name, name, kind), []).append(gain)
                log("SEARCH126 %s %-8s %-11s cell %s (%s) second half: %.4f -> %.4f: %.2f %% fewer bits%s; lambda %s" % (
                    lib.name, "library", name, cname, kind, before, after, 100 * gain, clean,
                    " ".join("%d:%g" % kv for kv in sorted(chosen.items()))))
    log("SEARCH126 means of the seeds:")
    mean = {key: float(np.mean(v)) for key, v in results.items()}
    for key, v in sorted(mean.items()):
        log("  %-40s %.2f %%" % (" ".join(key), 100 * v))

    def rule(letter, libname, kind):
        g = mean.get((libname, "search K=%d" % K_RULE, kind))
        c = mean.get((libname, "other K=%d" % K_RULE, kind))
        if g is None or c is None:
            return
        ok = g >= 0.003 and g >= 2 * max(c, 0)
        log("SEARCH126 %s. %s library on the %s cell: search %.2f %%, other articles' documents %.2f %% -> %s" % (
            letter, libname, kind, 100 * g, 100 * c, "build search into the cell" if ok else "leave"))

    rule("A", "foreign", "foreign")
    rule("B", "own", "bytes")
    g, c = mean.get(("foreign", "search K=%d" % K_RULE, "foreign")), mean.get(
        ("foreign", "search K=%d" % K_RULE, "foreign", "clean"))
    if g is not None and c is not None:
        log("SEARCH126 C. without the long copies %.2f %% of %.2f %%%s" % (
            100 * c, 100 * g, ": a caveat (less than half)" if c < g / 2 else ""))
    log("search126 done (%.0f s)" % (time.time() - t0))


if __name__ == "__main__":
    main()
