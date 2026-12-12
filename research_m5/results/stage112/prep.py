"""Stage 112, the corpora: real text from fixed public sources, cut into
documents and split into train / valid / test by source (a file or a book).

    python prep.py dev          the development corpora
    python prep.py test         the test corpora (run once, after the freeze)
    python prep.py NAME ...     the named corpora

Every corpus goes to data/NAME/{train,valid,test,more}.bin (the bytes of the
documents, one after another) with .idx (the end offset of each document,
int64), .src (the number of the source of each document, int32) and
meta.json (the sources of each split, the sizes and the sha256 of each .bin).  Downloads are kept in data/raw/NAME/.  Nothing in
data/ is committed.

The rules are the same for every corpus:
  * a source is one file of code, one book, or one 200 KB piece of a dump;
  * code files: valid UTF-8, 2 KB .. 200 KB, no line longer than 1000 bytes,
    exact duplicates dropped; one file is one document;
  * books and dumps are cut into documents of about 200 KB at a line break;
  * sources are sorted by name and shuffled with seed 112; documents of the
    first sources go to test until it holds TEST bytes, of the next ones to
    valid until VALID bytes, of the next ones to train until TRAIN bytes, and
    what is left goes to "more" until MORE bytes: text that no model is
    taught on, kept to enlarge the memory of the cell without touching its
    weights.

For the general reader each set also gets the corpora no-NAME: equal shares
of the train, valid and test text of the other corpora of the set and none
of the text of NAME.
"""
import hashlib
import html
import io
import json
import os
import random
import re
import subprocess
import sys
import tarfile
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
TRAIN, VALID, TEST, MORE = 6_000_000, 300_000, 1_000_000, 6_000_000
PIECE = 200_000
SEED = 112

DJANGO = ("https://files.pythonhosted.org/packages/be/a6/"
          "46e250737d46e955e048f6bbc2948fb22f0de3f3ab828d3803070dc1260e/Django-5.0.tar.gz")
CPYTHON = "https://www.python.org/ftp/python/3.12.4/Python-3.12.4.tgz"
ENWIK8 = "https://mattmahoney.net/dc/enwik8.zip"
GUTENBERG = "https://www.gutenberg.org/cache/epub/%d/pg%d.txt"
AZLIB = "http://az.lib.ru/%s/%s.shtml"

CORPORA = {
    # development
    "py-dev": dict(kind="tar", url=DJANGO, include=r"\.py$"),
    "en-dev": dict(kind="gutenberg", ids=[1342, 158, 1400, 98, 1260, 2701, 145, 76, 345, 174,
                                         84, 110, 5658, 1661, 36]),
    "ru-dev": dict(kind="azlib", works=[("c/chehow_a_p", "text_%04d" % n)
                                        for n in (10, 20, 30, 40, 50, 60, 70, 80, 90, 100)]),
    # test
    "py": dict(kind="tar", url=CPYTHON, include=r"^Python-3\.12\.4/Lib/.*\.py$"),
    "c": dict(kind="tar", url=CPYTHON,
              include=r"^Python-3\.12\.4/(Objects|Python|Modules|Parser|Include|PC|Programs)/.*\.[ch]$"),
    "en": dict(kind="gutenberg", ids=[2600, 2554, 28054, 135, 1184, 599, 2833, 4300, 82, 25344,
                                     829, 521, 215, 164, 2226, 155]),
    "wiki": dict(kind="zip", url=ENWIK8, member="enwik8", first=10_000_000),
    "ru": dict(kind="azlib", works=(
        [("t/tolstoj_lew_nikolaewich", "text_%04d" % n) for n in (40, 50, 60, 70, 80, 90)]
        + [("d/dostoewskij_f_m", "text_%04d" % n) for n in (60, 70, 80, 90, 100, 110, 120, 130)]
        + [("t/turgenew_i_s", "text_%04d" % n) for n in (10, 20, 30, 40, 280, 80)]
        + [("g/gogolx_n_w", "text_%04d" % n) for n in (140, 10, 20)])),
}
DEV = ("py-dev", "en-dev", "ru-dev")
TESTS = ("py", "c", "en", "wiki", "ru")


def fetch(url, path):
    """Download url to path unless it is already there."""
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    part = path + ".part"
    for attempt in range(4):
        code = subprocess.call(["curl", "-s", "-L", "--fail", "-m", "600", "-o", part, url])
        if code == 0 and os.path.getsize(part) > 0:
            os.replace(part, path)
            return path
    raise RuntimeError("could not download %s" % url)


def pieces(data):
    """Cut a long text into documents of about PIECE bytes at a line break."""
    out, start = [], 0
    while len(data) - start > PIECE * 3 // 2:
        cut = data.find(b"\n", start + PIECE)
        if cut < 0:
            break
        out.append(data[start:cut + 1])
        start = cut + 1
    out.append(data[start:])
    return [d for d in out if d]


def code_files(spec, raw):
    """(name, [document]) for every acceptable file of a tar archive."""
    path = fetch(spec["url"], os.path.join(raw, os.path.basename(spec["url"])))
    want, seen, out = re.compile(spec["include"]), set(), []
    with tarfile.open(path) as tar:
        for member in tar:
            if not member.isfile() or not want.search(member.name):
                continue
            if not 2_000 <= member.size <= 200_000:
                continue
            data = tar.extractfile(member).read().replace(b"\r\n", b"\n")
            try:
                data.decode("utf-8")
            except UnicodeDecodeError:
                continue
            if max(len(line) for line in data.split(b"\n")) > 1000:
                continue
            digest = hashlib.sha1(data).digest()
            if digest in seen:
                continue
            seen.add(digest)
            out.append((member.name, [data]))
    return out


def gutenberg(spec, raw):
    out = []
    for number in spec["ids"]:
        path = fetch(GUTENBERG % (number, number), os.path.join(raw, "pg%d.txt" % number))
        text = open(path, "rb").read().decode("utf-8", "replace").replace("\r\n", "\n")
        text = text.lstrip("﻿")
        start = re.search(r"\*\*\* ?START OF TH[EI]S? PROJECT GUTENBERG EBOOK[^\n]*\n", text)
        end = re.search(r"\*\*\* ?END OF TH[EI]S? PROJECT GUTENBERG EBOOK", text)
        text = text[start.end() if start else 0:end.start() if end else len(text)].strip("\n") + "\n"
        out.append(("pg%05d" % number, pieces(text.encode("utf-8"))))
    return out


def azlib(spec, raw):
    out = []
    for author, work in spec["works"]:
        name = author.split("/")[1] + "-" + work
        path = fetch(AZLIB % (author, work), os.path.join(raw, name + ".shtml"))
        text = open(path, "rb").read().decode("cp1251", "replace")
        marks = [m.start() for m in re.finditer(r"<!-+ Собственно произведение -+>", text)]
        if len(marks) >= 2:
            text = text[marks[0]:marks[-1]]
        text = re.sub(r"(?is)<(script|style|head)\b.*?</\1>", "", text)
        text = re.sub(r"(?is)<!--.*?-->", "", text)
        text = text.replace("\r", "")
        text = re.sub(r"(?i)<(br|dd|p|div|h\d|li|tr)\b[^>]*>", "\n", text)
        text = re.sub(r"<[^>]*>", "", text)
        text = html.unescape(text).replace("\xa0", " ")
        text = re.sub(r"[ \t]+\n", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text).strip("\n") + "\n"
        out.append((name, pieces(text.encode("utf-8"))))
    return out


def dump(spec, raw):
    path = fetch(spec["url"], os.path.join(raw, os.path.basename(spec["url"])))
    with zipfile.ZipFile(path) as z:
        data = z.open(spec["member"]).read(spec["first"])
    cut = data.rfind(b"\n")
    docs = pieces(data[:cut + 1])
    return [("piece%03d" % i, [d]) for i, d in enumerate(docs)]


KINDS = dict(tar=code_files, gutenberg=gutenberg, azlib=azlib, zip=dump)


def build(name):
    spec = CORPORA[name]
    raw = os.path.join(DATA, "raw", name)
    sources = sorted(KINDS[spec["kind"]](spec, raw))
    random.Random(SEED).shuffle(sources)
    splits = {"test": [], "valid": [], "train": [], "more": []}
    origin = {"test": [], "valid": [], "train": [], "more": []}
    used = {"test": [], "valid": [], "train": [], "more": []}
    limits = (("test", TEST), ("valid", VALID), ("train", TRAIN), ("more", MORE))
    which, size = 0, 0
    for source, docs in sources:
        if which >= len(limits):
            break
        split, limit = limits[which]
        used[split].append(source)
        for doc in docs:
            if size >= limit:
                break
            splits[split].append(doc)
            origin[split].append(len(used[split]) - 1)
            size += len(doc)
        if size >= limit:
            which, size = which + 1, 0
    out = os.path.join(DATA, name)
    os.makedirs(out, exist_ok=True)
    meta = {"corpus": name, "sources_total": len(sources)}
    for split, docs in splits.items():
        blob = b"".join(docs)
        path = os.path.join(out, split + ".bin")
        if not (os.path.exists(path) and open(path, "rb").read() == blob):
            with open(path, "wb") as f:
                f.write(blob)
            np.cumsum([len(d) for d in docs], dtype=np.int64).tofile(os.path.join(out, split + ".idx"))
            np.array(origin[split], dtype=np.int32).tofile(os.path.join(out, split + ".src"))
        meta[split] = dict(bytes=len(blob), documents=len(docs), sources=used[split],
                           sha256=hashlib.sha256(blob).hexdigest())
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1, ensure_ascii=False)
    print("%-7s sources %4d | " % (name, len(sources)) + " | ".join(
        "%s %7.3f MB, %4d documents, %3d sources" % (
            s, meta[s]["bytes"] / 1e6, meta[s]["documents"], len(meta[s]["sources"]))
        for s in ("train", "valid", "test", "more")), flush=True)
    for s in ("train", "valid", "test", "more"):
        print("        %s sha256 %s" % (s, meta[s]["sha256"]), flush=True)


def documents(name, split):
    """The documents of a built split with the number of the source of each."""
    folder = os.path.join(DATA, name)
    blob = open(os.path.join(folder, split + ".bin"), "rb").read()
    ends = np.fromfile(os.path.join(folder, split + ".idx"), dtype=np.int64)
    source = np.fromfile(os.path.join(folder, split + ".src"), dtype=np.int32)
    begins = [0] + list(ends[:-1])
    return [(blob[b:e], int(s)) for b, e, s in zip(begins, ends, source)]


def mix(name, others):
    """The corpus no-NAME: the text a general reader is taught on before it
    reads NAME.  Each of the other corpora gives the first documents of its
    train, valid and test text up to an equal share of the usual size."""
    out = os.path.join(DATA, "no-" + name)
    os.makedirs(out, exist_ok=True)
    meta = {"corpus": "no-" + name, "made of": list(others)}
    for split, limit in (("train", TRAIN), ("valid", VALID), ("test", TEST), ("more", 0)):
        docs = []
        for other in others if limit else ():
            size = 0
            for doc, source in documents(other, split):
                if size >= limit // len(others):
                    break
                docs.append((doc, (other, source)))
                size += len(doc)
        random.Random(SEED).shuffle(docs)
        number = {}
        origin = [number.setdefault(key, len(number)) for _, key in docs]
        blob = b"".join(doc for doc, _ in docs)
        with open(os.path.join(out, split + ".bin"), "wb") as f:
            f.write(blob)
        np.cumsum([len(doc) for doc, _ in docs], dtype=np.int64).tofile(os.path.join(out, split + ".idx"))
        np.array(origin, dtype=np.int32).tofile(os.path.join(out, split + ".src"))
        meta[split] = dict(bytes=len(blob), documents=len(docs), sources=len(number),
                           sha256=hashlib.sha256(blob).hexdigest())
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1, ensure_ascii=False)
    print("%-10s of %s | " % ("no-" + name, ", ".join(others)) + " | ".join(
        "%s %7.3f MB, %4d documents, %3d sources" % (
            s, meta[s]["bytes"] / 1e6, meta[s]["documents"], meta[s]["sources"])
        for s in ("train", "valid", "test")), flush=True)


def main():
    for arg in sys.argv[1:]:
        names = DEV if arg == "dev" else TESTS if arg == "test" else (arg,)
        for name in names:
            build(name)
        if arg in ("dev", "test"):
            for name in names:
                mix(name, [other for other in names if other != name])


if __name__ == "__main__":
    main()
