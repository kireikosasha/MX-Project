"""Stage 185: the library grows.  Until now a question looked for its page among the 20 thousand paragraphs of SQuAD
(stage 156; sole8 of stage 168 holds every question alone under the paragraph found first).  Here the paragraphs of
the articles of enwik9 (the first 10^9 bytes of the English Wikipedia of March 2006) join the library, lightly
cleaned of the wiki markup, and the same search with no weights (BM25 of search156.py, the words of the title count,
the constants are not tuned) finds a page for every question again:

    base   the paragraphs of SQuAD alone: the search of stage 156 made again -- a check, it must find the pages of sole8
    mid    and every tenth paragraph of enwik9
    wide   and every paragraph of enwik9

    python -I find185.py --train train-v1.1.json --dev dev-v1.1.json --taken taken.jsonl --probes school-probes.jsonl \
        --sole sole8 --sole-probes sole-probes.jsonl --enwik9 enwik9 --out DIR

writes DIR/mid8 and DIR/wide8 (sole8 with the page of every question replaced by the page found first in the larger
library; the question and its answer stand under it as in sole8), DIR/mid-probes.jsonl and DIR/wide-probes.jsonl
(cond: mid, wide; found: the page is the paragraph of the question; inside: the answer stands in the page as it is
written; source: squad or enwik9; same: the page is the one of sole8), DIR/found.mid.jsonl and DIR/found.wide.jsonl
(the three pages found first for every question) and DIR/find.json (the numbers of the search).

A paragraph of enwik9 is a line of the text of an article (not a redirect, not a page of another namespace) that
after the cleaning is 250 to 1500 bytes long, begins with a capital letter, a digit or a quotation mark, ends as a
sentence ends, is mostly letters and has no markup left.  The cleaning: comments, references, formulas and other tags
are removed, templates are removed, links to images and to other languages are removed, a link becomes its label,
the marks of bold and italic are removed.  Nothing is taught and nothing is chosen by the questions: the words of
the questions only say which words of the pages have to be counted.
"""
import argparse
import array
import hashlib
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage145"))
sys.path.insert(0, os.path.join(HERE, "..", "stage156"))
from text145 import HEAD, MB, TAIL, TEST, escape  # noqa: E402
import search156  # noqa: E402
from search156 import B, K1, unescape, words_of  # noqa: E402

SIZE = TEST[1] - TEST[0]
OPEN = b'<text xml:space="preserve">'
LEAST, MOST = 250, 1500
LEVELS = ("base", "mid", "wide")
TENTH = 10
OTHER = ("Wikipedia:", "Template:", "Category:", "Image:", "User:", "MediaWiki:", "Help:", "Portal:", "Talk:")
COMMENT = re.compile(r"&lt;!--.*?--&gt;")
REF1 = re.compile(r"&lt;ref\b(?:(?!&lt;|&gt;).){0,200}?/&gt;", re.I)
REF2 = re.compile(r"&lt;ref\b.*?&lt;/ref&gt;", re.I)
BLOCK = re.compile(r"&lt;(math|gallery|timeline|code|pre|nowiki|sup|small)\b.*?&lt;/\1&gt;", re.I)
TAG = re.compile(r"&lt;/?[a-zA-Z](?:(?!&lt;|&gt;).){0,200}?&gt;")
TEMPLATE = re.compile(r"\{\{[^{}]*\}\}")
FILE = re.compile(r"\[\[\s*:?(?:Image|File|Category|Media)\s*:[^\[\]]*(?:\[\[[^\[\]]*\]\][^\[\]]*)*\]\]", re.I)
TONGUE = re.compile(r"\[\[[a-z]{2,3}(?:-[a-z\-]{2,12})?:[^\[\]]*\]\]")
LINK = re.compile(r"\[\[(?:[^\[\]|]*\|)?([^\[\]|]*)\]\]")
OUTER = re.compile(r"\[(?:https?|ftp)://[^\s\]]*\s*([^\]]*)\]")
QUOTES = re.compile(r"'{2,}")
LEFT = ("[[", "]]", "{{", "}}", "{|", "|}", "&lt;", "&gt;", "://", "|")
ENDS = (".", "!", "?", ")", "&quot;")
T0 = time.time()


def log(s):
    print("%s (%.0f s)" % (s, time.time() - T0), flush=True)


def clean(s):
    """A line of an article without the wiki markup, the spaces single; the entities of XML stay as they are."""
    s = COMMENT.sub("", s)
    s = REF1.sub("", s)
    s = REF2.sub("", s)
    s = BLOCK.sub("", s)
    s = TAG.sub("", s)
    for _ in range(3):
        s, n = TEMPLATE.subn("", s)
        if not n:
            break
    s = FILE.sub("", s)
    s = TONGUE.sub("", s)
    s = LINK.sub(r"\1", s)
    s = OUTER.sub(r"\1", s)
    s = QUOTES.sub("", s)
    s = s.replace("&amp;nbsp;", " ").replace("&amp;ndash;", "\u2013").replace("&amp;mdash;", "\u2014")
    return " ".join(s.split())


def page_of(s):
    """The line as a page of the library, or None when it is not a paragraph of prose."""
    c = clean(s)
    if not c or not (LEAST <= len(c.encode()) <= MOST):
        return None
    if not (c[0].isupper() or c[0].isdigit() or c.startswith("&quot;")) or not c.endswith(ENDS):
        return None
    if any(m in c for m in LEFT):
        return None
    if sum(ch.isalpha() or ch == " " for ch in c) < 0.85 * len(c):
        return None
    return c


def enwik_pages(path, limit):
    """(title, paragraph) for the paragraphs of the articles of enwik9, in the order of the file; the title and the
    paragraph are written as the file writes them (the entities of XML are not opened)."""
    title, inside, skip, pos = "", False, True, 0
    with open(path, "rb") as fh:
        for raw in fh:
            pos += len(raw)
            if limit and pos > limit:
                break
            if not inside:
                if raw.startswith(b"    <title>"):
                    title = raw[11:raw.rindex(b"</title>")].decode("utf-8", "replace")
                    skip = title.startswith(OTHER) or " talk:" in title
                    continue
                i = raw.find(OPEN)
                if i < 0:
                    continue
                raw = raw[i + len(OPEN):]
                inside = True
                if raw[:9].upper() == b"#REDIRECT":
                    skip = True
            j = raw.find(b"</text>")
            if j >= 0:
                raw, inside = raw[:j], False
            if skip or len(raw) < LEAST:
                continue
            first = raw[:1]
            if not (first.isalnum() or first in b"'[&"):
                continue
            page = page_of(raw.decode("utf-8", "replace"))
            if page:
                yield title, page


class Library:
    """The pages (the paragraphs of SQuAD first, as stage 156 orders them, then those of enwik9) and what BM25 needs
    of them: the length of every page in words and, for the words the questions use, how often a page has them."""

    def __init__(self, vocab):
        self.vocab = vocab  # word -> its number
        self.title, self.text, self.tier = [], [], array.array("b")
        self.length = array.array("i")
        self.pw, self.pd, self.pt = array.array("i"), array.array("i"), array.array("i")

    def add(self, title, text, words, tier):
        doc = len(self.text)
        self.title.append(title)
        self.text.append(text)
        self.tier.append(tier)
        self.length.append(len(words))
        count = {}
        get = self.vocab.get
        for w in words:
            i = get(w)
            if i is not None:
                count[i] = count.get(i, 0) + 1
        for i, c in count.items():
            self.pw.append(i)
            self.pd.append(doc)
            self.pt.append(c)
        return doc

    def seal(self):
        self.tier = np.frombuffer(self.tier, dtype=np.int8)
        self.length = np.frombuffer(self.length, dtype=np.int32).astype(np.float64)
        self.pw = np.frombuffer(self.pw, dtype=np.int32)
        self.pd = np.frombuffer(self.pd, dtype=np.int32)
        self.pt = np.frombuffer(self.pt, dtype=np.int32)

    def level(self, most):
        """The index of the pages whose tier is at most `most`."""
        docs = self.tier <= most
        n, mean = int(docs.sum()), float(self.length[docs].mean())
        keep = docs[self.pd]
        w, d, t = self.pw[keep], self.pd[keep], self.pt[keep].astype(np.float64)
        order = np.argsort(w, kind="stable")
        w, d, t = w[order], d[order], t[order]
        val = t * (K1 + 1.0) / (t + K1 * (1.0 - B + B * self.length[d] / mean))
        ptr = np.searchsorted(w, np.arange(len(self.vocab) + 1))
        df = np.diff(ptr).astype(np.float64)
        idf = np.log(1.0 + (n - df + 0.5) / (df + 0.5))
        return dict(n=n, out=np.flatnonzero(~docs), d=d, val=val, ptr=ptr, idf=idf)

    def find(self, index, words, k):
        """The k pages with the highest score, the best first (ties: the earlier page)."""
        s = np.zeros(len(self.text))
        for i in words:
            a, b = index["ptr"][i], index["ptr"][i + 1]
            if b > a:
                s[index["d"][a:b]] += index["idf"][i] * index["val"][a:b]
        s[index["out"]] = -1.0
        kth = np.partition(s, len(s) - k)[len(s) - k]
        cand = np.flatnonzero(s >= kth)
        return cand[np.lexsort((cand, -s[cand]))][:k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--taken", required=True)
    ap.add_argument("--probes", required=True, help="school-probes.jsonl of the school of stage 145")
    ap.add_argument("--sole", required=True, help="sole8 of stage 168")
    ap.add_argument("--sole-probes", required=True)
    ap.add_argument("--enwik9", required=True)
    ap.add_argument("--bytes", type=int, default=0, help="a trial: only the first N bytes of enwik9")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    valid, train, _ = search156.load(args)
    home, question = {}, {}
    for i, page in enumerate(valid):
        for uuid, q, _ in page["asked"]:
            home[uuid], question[uuid] = i, q
    with open(args.sole, "rb") as fh:
        sole = fh.read()
    assert len(sole) == 100 * MB
    region = sole[TEST[0]:TEST[1]]
    with open(args.sole_probes) as fh:
        probes = [json.loads(l) for l in fh]
    assert all(a["at"] < b["at"] for a, b in zip(probes, probes[1:])), "the probes are not in the order of the text"
    asked = []  # what sole8 holds for every question: the paragraph found by stage 156, the question, the answer
    for p in probes:
        at = p["at"]
        a = region.rfind(OPEN, 0, at)
        assert a >= 0 and region.find(b"</text>", a, at) < 0
        begin = a + len(OPEN)
        end = region.find(b"\n\n", begin, at)
        q = region.rfind(b"\n\n", begin, at) + 2
        assert end > begin and region[at - 1:at] == b" " and region[at:at + p["length"]] == p["obj"].encode()
        assert region[q:at - 1].decode() == question[p["uuid"]], "the question is not the one of SQuAD"
        asked.append((region[begin:end], region[q:at - 1], region[at:at + p["length"]]))

    vocab = {}
    for p in probes:
        for w in words_of(unescape(question[p["uuid"]])):
            vocab.setdefault(w, len(vocab))
    lib = Library(vocab)
    for page in valid + train:
        lib.add(page["title"], page["text"], words_of(unescape(page["text"]) + " " + page["title"]), 0)
    squad = len(lib.text)
    log("the library: %d paragraphs of SQuAD (%d of its dev set first); the %d questions use %d words" % (
        squad, len(valid), len(probes), len(vocab)))
    n = 0
    for title, text in enwik_pages(args.enwik9, args.bytes):
        lib.add(title, text, words_of(unescape(text) + " " + unescape(title)), 1 if n % TENTH == 0 else 2)
        n += 1
        if n % 200000 == 0:
            log("  %d paragraphs of enwik9" % n)
    lib.seal()
    log("the library: %d paragraphs of %d articles of enwik9%s, %.0f bytes a paragraph; %d counts of words kept" % (
        n, len(set(lib.title[squad:])), " (its first %d bytes)" % args.bytes if args.bytes else "",
        float(np.mean([len(t.encode()) for t in lib.text[squad:]])) if n else 0.0, len(lib.pw)))

    os.makedirs(args.out, exist_ok=True)
    numbers = dict(squad=squad, enwik9=n, bytes=args.bytes, levels={})
    for most, name in enumerate(LEVELS):
        index = lib.level(most)
        found = [lib.find(index, sorted({vocab[w] for w in words_of(unescape(question[p["uuid"]]))}), 3)
                 for p in probes]
        del index
        rows = []
        for p, f in zip(probes, found):
            own = home[p["uuid"]]
            there = [p["obj"] in lib.text[int(i)] for i in f]
            rows.append(dict(part=p["part"], first=int(f[0]) == own, three=own in [int(i) for i in f],
                             inside=bool(there[0]), inside3=bool(any(there)), enwik=int(f[0]) >= squad,
                             same=lib.text[int(f[0])].encode() == asked[len(rows)][0]))
        said = {}
        for part in ("dev", "test"):
            r = [x for x in rows if x["part"] == part]
            said[part] = {k: 100.0 * float(np.mean([x[k] for x in r])) for k in
                          ("first", "three", "inside", "inside3", "enwik", "same")}
            said[part]["questions"] = len(r)
            log("%s (%d pages), the %s half: the paragraph of the question is the first found for %.1f %%, among "
                "the first three for %.1f %%; the answer stands in the first page for %.1f %%, in one of three for "
                "%.1f %%; the first page is a paragraph of enwik9 for %.1f %%, the page of sole8 for %.1f %%" % (
                    name, int((lib.tier <= most).sum()), part, said[part]["first"], said[part]["three"],
                    said[part]["inside"], said[part]["inside3"], said[part]["enwik"], said[part]["same"]))
        numbers["levels"][name] = dict(pages=int((lib.tier <= most).sum()), **said)

        if name == "base":
            agree = sum(x["same"] for x in rows)
            numbers["agree"] = agree
            log("the check: the search made again finds the page of sole8 for %d of %d questions" % (
                agree, len(probes)))
            if agree < 0.99 * len(probes):
                log("the search of stage 156 is not repeated: stopped")
                sys.exit(1)
            continue

        out, lines = bytearray(), []
        for k, (p, f) in enumerate(zip(probes, found)):
            i = int(f[0])
            text = lib.text[i].encode()
            title = escape(lib.title[i]) if i < squad else lib.title[i]
            head = (HEAD % (title, k + 1, k + 1)).encode() + text + b"\n\n" + asked[k][1] + b" "
            lines.append(dict(uuid=p["uuid"], relation="squad", obj=p["obj"], cond=name, form="plain",
                              at=len(out) + len(head), length=p["length"], in_passage=True, in_subject=False,
                              nth=p["nth"], split="test", part=p["part"], found=bool(i == home[p["uuid"]]),
                              inside=bool(asked[k][2] in text), source="squad" if i < squad else "enwik9",
                              same=bool(text == asked[k][0])))
            out += head + asked[k][2] + TAIL
        assert len(out) <= SIZE, (len(out), SIZE)
        new = sole[:TEST[0]] + bytes(out) + b"\n" * (SIZE - len(out))
        assert len(new) == 100 * MB
        for r in lines:
            assert new[TEST[0] + r["at"]:TEST[0] + r["at"] + r["length"]] == r["obj"].encode()
        with open(os.path.join(args.out, name + "8"), "wb") as fh:
            fh.write(new)
        with open(os.path.join(args.out, name + "-probes.jsonl"), "w") as fh:
            for r in lines:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        with open(os.path.join(args.out, "found.%s.jsonl" % name), "w") as fh:
            for p, f in zip(probes, found):
                for rank, i in enumerate(f):
                    i = int(i)
                    fh.write(json.dumps(dict(uuid=p["uuid"], part=p["part"], rank=rank,
                                             source="squad" if i < squad else "enwik9", own=bool(i == home[p["uuid"]]),
                                             title=lib.title[i], text=lib.text[i]), ensure_ascii=False) + "\n")
        numbers["levels"][name]["sha256"] = hashlib.sha256(new).hexdigest()
        log("%s8: %d questions, each alone on the page found first among %d pages; the pages take %d of %d bytes; "
            "sha256 %s" % (name, len(lines), numbers["levels"][name]["pages"], len(out), SIZE,
                           numbers["levels"][name]["sha256"]))
    with open(os.path.join(args.out, "find.json"), "w") as fh:
        json.dump(numbers, fh, indent=1)
    log("FIND185 done")


if __name__ == "__main__":
    main()
