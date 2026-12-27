"""Stage 181: a text where the questions stand apart from their pages.  In every text of the reader line a question
stands under a page, so the cell reads it after the page and its states at the words of the question know the page.
A library that is read once, before any question is asked, cannot give that: the question has to be read apart.

apart8 -- enwik8 with its bytes 95..100 MB replaced by one page that holds nothing but questions: every question of
the school texts and of the text the device is tested on, each once, one on a line with an empty line between, in a
random order, without the pages and without the answers.  apart-probes.jsonl says where every question stands (at:
its first byte among the bytes of the test part; length; uuid; text: the text it was taken from).

A question is taken from its text as it stands there: the bytes of its line up to the space before the answer.

    python -I text181.py --enwik8 enwik8 --text NAME TEXT PROBES [--text NAME TEXT PROBES ...] --out data
"""
import argparse
import hashlib
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage145"))
import text145 as T  # noqa: E402

SIZE = T.TEST[1] - T.TEST[0]
log = T.log


def questions_of(name, text, probes):
    """(uuid, the bytes of the question, the name of the text, its part) for every answer of a text."""
    with open(text, "rb") as fh:
        fh.seek(T.TEST[0])
        x = fh.read()
    assert len(x) == SIZE, text
    out = []
    with open(probes) as fh:
        for p in map(json.loads, fh):
            a = p["at"]
            assert x[a - 1:a] == b" " and x[a:a + p["length"]] == p["obj"].encode(), "the probes are not of %s" % text
            s = x.rfind(b"\n\n", 0, a) + 2
            q = x[s:a - 1]
            assert s >= 2 and q and b"\n" not in q and b"<" not in q, "a question is not a line of %s" % text
            out.append((p["uuid"], q, name, p.get("part", "")))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enwik8", required=True)
    ap.add_argument("--text", nargs=3, action="append", required=True, metavar=("NAME", "TEXT", "PROBES"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    with open(args.enwik8, "rb") as fh:
        e8 = fh.read()
    assert len(e8) == 100 * T.MB
    asked = []
    for name, text, probes in args.text:
        got = questions_of(name, text, probes)
        log("%s: %d questions, %d bytes" % (name, len(got), sum(len(q[1]) for q in got)))
        asked += got
    assert len({q[0] for q in asked}) == len(asked), "a question stands in two texts"
    random.Random(181).shuffle(asked)
    page = bytearray((T.HEAD % ("Questions", 181000, 181000)).encode())
    probes = []
    for k, (uuid, q, name, part) in enumerate(asked):
        if k:
            page += b"\n\n"
        probes.append(dict(uuid=uuid, at=len(page), length=len(q), text=name, part=part))
        page += q
    page += T.TAIL
    assert len(page) <= SIZE, "the questions take %d bytes, the test part holds %d" % (len(page), SIZE)
    region = bytes(page) + b"\n" * (SIZE - len(page))
    text = e8[:T.TEST[0]] + region
    assert len(text) == 100 * T.MB and text[:T.TRAIN] == e8[:T.TRAIN]
    for p, (_, q, _, _) in zip(probes, asked):
        assert region[p["at"]:p["at"] + p["length"]] == q
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "apart8"), "wb") as fh:
        fh.write(text)
    with open(os.path.join(args.out, "apart-probes.jsonl"), "w") as fh:
        for p in probes:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    log("apart8: %d bytes, sha256 %s; %d questions in apart-probes.jsonl take %d bytes of the %d of the test part" % (
        len(text), hashlib.sha256(text).hexdigest(), len(probes), len(page), SIZE))


if __name__ == "__main__":
    main()
