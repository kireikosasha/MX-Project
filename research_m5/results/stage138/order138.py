"""Stage 138: the same foreign text in another order.  Stage 134 read the test with the library cut at several sizes
in the order of the pages (the oldest first).  Here the pages come in the order a search gives them, and the same
sizes are counted and read again.

  select  For every page that has bytes in valid or in the standard test, a query: the words (4 and more letters or
          digits, ASCII lower case -- the words of stage 126) of its title and of the first 512 bytes of its text.
          A page of the library (enwik9 beyond its first 100 MB and the cleaned new pages of stage 131) scores the
          sum of log(pages / pages with the word) over the words of the query it has, times the length factor of
          BM25 (k1 = 1.2, b = 0.75, every word counted once); a word met in more than 10 % of the pages is not
          looked for.  The found pages go in turns: the best page of every query, then the second
          best of every query, and so on; a page already taken is passed over.  The first 32 KB of a found page are
          counted.  Written next to it, for comparison: pages in a random order (seed 138, the first 32 KB of each),
          the youngest pages (the end of the new pages, whole), the oldest pages (the start of enwik9 beyond 100 MB,
          whole -- a check against stage 134).  And two masks: the places of valid and of the test that a query has
          seen (from the start of a page to the 512th byte of its text), joined with the mask of long copies.
  count   The tables of build134.py (only the contexts that valid and the test ask for) over the pages of a list, in
          its order, saved at the sizes named.

    python order138.py select --enwik8 E8 --enwik9 E9 --more more-clean.xml --copies ../stage131/data --out data/order
    python order138.py count --enwik8 E8 --enwik9 E9 --more more-clean.xml --list data/order/search.npz \
        --out data/tables/search --sizes 90 270 900 --orders 8
"""
import argparse
import multiprocessing
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage134"))
import build134  # noqa: E402
from build134 import MB, U8, build131, cache, foreign123, lm  # noqa: E402

WORD = re.compile(rb"[0-9a-z\x80-\xff]{4,}")
TITLE = re.compile(rb"<title>([^<]*)</title>")
HEAD = 512          # bytes of the text of a page that its query sees
COMMON = 0.10       # a word met in a greater share of the pages is not looked for
K1, B = 1.2, 0.75   # BM25 with every word counted once: a long page needs more of the words
CAP = 32 * 1024     # bytes of a found page that are counted
TOP = 4000          # pages kept for a query
CHUNK = 45 * MB
SAMPLE = 90 * MB    # the common words are dropped by this much of the library before the rest is read
ROOM = 950 * MB     # a list holds a little more than the greatest size counted
VOCAB = {}


def chunks(path, start, end):
    """(position, bytes) of a file from start to end, cut at the starts of pages."""
    pos = start
    with open(path, "rb") as fh:
        while pos < end:
            fh.seek(pos)
            raw = fh.read(min(CHUNK, end - pos))
            if pos + len(raw) < end:
                cut = raw.rfind(b"\n  <page>")
                if cut > 0:
                    raw = raw[:cut + 1]
            yield pos, raw
            pos += len(raw)


def index_chunk(job):
    """The pages of a piece and the (word of the vocabulary, page) pairs of it."""
    pos, raw = job
    begins = cache.doc_starts(raw)
    ends = np.concatenate([begins[1:], [len(raw)]])
    low = raw.lower()
    pw, pd = [], []
    for d, (s, e) in enumerate(zip(begins.tolist(), ends.tolist())):
        ids = {VOCAB[w] for w in WORD.findall(low, s, e) if w in VOCAB}
        if ids:
            pw.append(np.fromiter(ids, np.int32, len(ids)))
            pd.append(np.full(len(ids), d, np.int32))
    none = np.zeros(0, np.int32)
    return pos + begins, ends - begins, np.concatenate(pw) if pw else none, np.concatenate(pd) if pd else none


def queries_of(data, splits):
    """For each split: the queries of its pages (sets of words) and the places of the split a query has seen."""
    starts = cache.doc_starts(data)
    out = []
    for lo, hi in splits:
        first = int(starts[starts <= lo][-1])
        mine = [first] + [int(v) for v in starts[(starts > lo) & (starts < hi)]]
        seen = np.zeros(hi - lo, bool)
        queries, names = [], []
        for s in mine:
            nxt = starts[starts > s]
            end = int(nxt[0]) if len(nxt) else len(data)
            head = data[s:min(s + 8192, end)]
            title = TITLE.search(head)
            t = head.find(b"<text")
            body = s + head.find(b">", t) + 1 if t >= 0 else s
            qend = min(body + HEAD, end)
            text = (title.group(1) if title else b"") + b" " + data[body:qend]
            queries.append(set(WORD.findall(text.lower())))
            names.append(title.group(1) if title else b"?")
            if qend > lo and s < hi:
                seen[max(s, lo) - lo:min(qend, hi) - lo] = True
        out.append((queries, seen, names))
    return out


def select(args):
    global VOCAB
    t0 = time.time()
    os.makedirs(args.out, exist_ok=True)
    data = open(args.enwik8, "rb").read()
    _, valid, test = cache.layout(data, "standard")
    (vq, vseen, vnames), (tq, tseen, _) = queries_of(data, (valid, test))
    for name, seen in (("valid", vseen), ("test", tseen)):
        copies = np.load(os.path.join(args.copies, name + "-copies.npy"))
        assert len(copies) == len(seen)
        np.save(os.path.join(args.out, name + "-mask.npy"), copies | seen)
        lm.log("order138 %s: %.2f %% of the places seen by a query, %.2f %% in long copies, %.2f %% in the mask" % (
            name, 100 * seen.mean(), 100 * copies.mean(), 100 * (copies | seen).mean()))
    del data
    queries = vq + tq
    words = sorted(set().union(*queries))
    VOCAB = {w: i for i, w in enumerate(words)}
    lm.log("order138: %d queries (%d of valid, %d of the test), %d words, %.1f words a query" % (
        len(queries), len(vq), len(tq), len(words), sum(map(len, queries)) / len(queries)))
    sources = ((args.enwik9, 100 * MB, 1000 * MB), (args.more, 0, os.path.getsize(args.more)))
    big, room, old = 900 * MB, ROOM, 95 * MB
    if args.limit:  # a quick check on the first --limit MB of each text
        sources = tuple((p, a, min(b, a + args.limit * MB)) for p, a, b in sources)
        big, room, old = args.limit * MB // 4, args.limit * MB // 4, args.limit * MB // 8
    # the common words, by the first SAMPLE bytes of the library
    docs, df = 0, np.zeros(len(words), np.int64)
    for job in chunks(args.enwik9, 100 * MB, 100 * MB + SAMPLE):
        offs, _, pw, _ = index_chunk(job)
        docs += len(offs)
        df += np.bincount(pw, minlength=len(words))
    common = df > COMMON * docs
    lm.log("order138: %d words are in more than %.0f %% of the first %d pages and are dropped (%.0f s)" % (
        int(common.sum()), 100 * COMMON, docs, time.time() - t0))
    VOCAB = {w: i for i, w in enumerate(words) if not common[i]}
    src, offs, lens, pw, pd = [], [], [], [], []
    base = 0
    with multiprocessing.Pool(args.workers) as pool:
        for i, (path, a, b) in enumerate(sources):
            for o, n, w, d in pool.imap(index_chunk, chunks(path, a, b)):
                src.append(np.full(len(o), i, np.int8))
                offs.append(o)
                lens.append(n)
                pw.append(w)
                pd.append(d + base)
                base += len(o)
            lm.log("order138: %s indexed, %d pages so far (%.0f s)" % (os.path.basename(path), base, time.time() - t0))
    src, offs, lens = np.concatenate(src), np.concatenate(offs), np.concatenate(lens)
    pw, pd = np.concatenate(pw), np.concatenate(pd)
    n = len(offs)
    order = np.argsort(pw, kind="stable")
    posting = pd[order]
    del order, pd
    df = np.bincount(pw, minlength=len(words))
    ptr = np.concatenate([[0], np.cumsum(df)])
    idf = np.where((df > 0) & (df <= COMMON * n), np.log(n / np.maximum(df, 1)), 0.0)
    lm.log("order138: library of %d pages, %d MB; %d (word, page) pairs; %d of %d words are looked for (%.0f s)" % (
        n, int(lens.sum()) // MB, len(pw), int((idf > 0).sum()), len(words), time.time() - t0))
    del pw
    factor = (K1 + 1) / (1 + K1 * (1 - B + B * lens / lens.mean()))
    ranks = np.full((TOP, len(queries)), -1, np.int64)
    asked = []
    for q, ws in enumerate(queries):
        ids = [VOCAB[w] for w in ws if w in VOCAB and idf[VOCAB[w]] > 0]
        asked.append(len(ids))
        if not ids:
            continue
        found = np.concatenate([posting[ptr[i]:ptr[i + 1]] for i in ids])
        weight = np.concatenate([np.full(ptr[i + 1] - ptr[i], idf[i]) for i in ids])
        score = np.bincount(found, weights=weight, minlength=n) * factor
        k = min(TOP, n - 1)
        top = np.argpartition(-score, k)[:k]
        top = top[np.lexsort((top, -score[top]))]
        top = top[score[top] > 0]
        ranks[:len(top), q] = top
        if q < args.show:  # for the record: what the first queries of valid find
            titles = []
            for d in top[:5].tolist():
                with open(sources[src[d]][0], "rb") as fh:
                    fh.seek(int(offs[d]))
                    m = TITLE.search(fh.read(400))
                titles.append((m.group(1) if m else b"?").decode("utf-8", "replace"))
            lm.log("  %s (%d words): %s" % (vnames[q].decode("utf-8", "replace"), len(ids), " | ".join(titles)))
    lm.log("order138: %.1f words looked for a query (the least %d); %.0f pages found a query (%.0f s)" % (
        np.mean(asked), min(asked), (ranks >= 0).sum() / len(queries), time.time() - t0))
    flat = ranks.reshape(-1)
    turn = np.repeat(np.arange(TOP), len(queries))
    keep = flat >= 0
    flat, turn = flat[keep], turn[keep]
    pages, where = np.unique(flat, return_index=True)
    first = np.sort(where)
    found, turn = flat[first], turn[first]
    use = np.minimum(lens[found], CAP)
    total = np.cumsum(use)
    for size in (90, 270, 900):
        at = int(np.searchsorted(total, size * MB))
        if at < len(total):
            lm.log("order138 search: %d MB are reached at turn %d (%d pages, %.1f %% of them of enwik9)" % (
                size, turn[at] + 1, at + 1, 100 * (src[found[:at + 1]] == 0).mean()))
    assert total[-1] >= room, "the found pages hold only %d MB" % (total[-1] // MB)
    m = int(np.searchsorted(total, room)) + 1
    np.savez(os.path.join(args.out, "search.npz"), src=src[found[:m]], off=offs[found[:m]], use=use[:m])
    lm.log("order138 search: %d pages, %d MB" % (m, int(use[:m].sum()) // MB))
    rng = np.random.default_rng(138)
    perm = rng.permutation(n)
    use = np.minimum(lens[perm], CAP)
    m = int(np.searchsorted(np.cumsum(use), room)) + 1
    np.savez(os.path.join(args.out, "random.npz"), src=src[perm[:m]], off=offs[perm[:m]], use=use[:m])
    lm.log("order138 random: %d pages, %d MB, %.1f %% of the pages of enwik9" % (
        m, int(use[:m].sum()) // MB, 100 * (src[perm[:m]] == 0).mean()))
    back = np.cumsum(lens[::-1])
    m = int(np.searchsorted(back, big)) + 1
    young = np.arange(n - m, n)
    assert (src[young] == 1).all()
    np.savez(os.path.join(args.out, "youngest.npz"), src=src[young], off=offs[young], use=lens[young])
    lm.log("order138 youngest: %d pages, %d MB" % (m, int(lens[young].sum()) // MB))
    m = int(np.searchsorted(np.cumsum(lens), old)) + 1
    np.savez(os.path.join(args.out, "oldest.npz"), src=src[:m], off=offs[:m], use=lens[:m])
    lm.log("order138 oldest: %d pages, %d MB" % (m, int(lens[:m].sum()) // MB))
    lm.log("order138 select done (%.0f s)" % (time.time() - t0))


def count(args):
    t0 = time.time()
    data = open(args.enwik8, "rb").read()
    asked = {k: build134.asked_contexts(data, k) for k in args.orders}
    del data
    tables = {k: [np.zeros(0, np.uint64), np.zeros(0, np.int64), []] for k in args.orders}
    pages = np.load(args.list)
    files = [open(args.enwik9, "rb"), open(args.more, "rb")]
    sizes = sorted(s * MB for s in args.sizes)
    read, buf, held = 0, [], 0

    def flush():
        nonlocal read, buf, held
        t = cache.Text(b"".join(buf))
        for k in args.orders:
            z = lm.context_of(t, k)
            ctx = z >> U8
            at = np.searchsorted(asked[k], ctx).clip(0, len(asked[k]) - 1)
            m = asked[k][at] == ctx
            del at, ctx
            u, c = np.unique((z[m] & lm.KEEP) | t.x[m].astype(np.uint64), return_counts=True)
            del z, m
            tables[k][2].append((u, c))
            if len(tables[k][2]) >= 4:
                keys, counts = build131.merge(tables[k][0], tables[k][1], tables[k][2])
                tables[k] = [keys, counts, []]
        read += t.n
        buf, held = [], 0
        lm.log("  %d MB read (%.0f s)" % (read // MB, time.time() - t0))

    for s, o, u in zip(pages["src"].tolist(), pages["off"].tolist(), pages["use"].tolist()):
        fh = files[s]
        fh.seek(o)
        raw = fh.read(u)
        # the library begins in the middle of a page (enwik9 at 100 MB): its tail is the first "page" of the index
        assert raw.startswith(b"  <page>") or (s == 0 and o == 100 * MB), "not the start of a page at %d" % o
        buf.append(raw if raw.endswith(b"\n") else raw + b"\n")
        held += len(buf[-1])
        if sizes and read + held >= sizes[0]:
            flush()
            build134.save(args.out, read, tables, asked, t0)
            sizes = [v for v in sizes if read < v]
            if not sizes:
                break
        elif held >= CHUNK:
            flush()
    if sizes:
        if held:
            flush()
        build134.save(args.out, read, tables, asked, t0)
    lm.log("order138 count done (%.0f s)" % (time.time() - t0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("select", "count"))
    ap.add_argument("--enwik8", required=True)
    ap.add_argument("--enwik9", required=True)
    ap.add_argument("--more", required=True, help="the new pages of stage 131, cleaned (clean131.py)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--copies", default="", help="select: the folder with valid-copies.npy and test-copies.npy")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="select, a quick check: only the first N MB of each text")
    ap.add_argument("--show", type=int, default=12, help="select: log what the first N queries of valid find")
    ap.add_argument("--list", default="", help="count: a list of pages written by select")
    ap.add_argument("--sizes", type=int, nargs="*", default=[], help="count: MB at which the tables are saved")
    ap.add_argument("--orders", type=int, nargs="+", default=list(foreign123.ORDERS))
    args = ap.parse_args()
    if args.what == "select":
        select(args)
    else:
        count(args)


if __name__ == "__main__":
    main()
