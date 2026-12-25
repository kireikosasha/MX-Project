"""Stage 164: a school where the place of a question says nothing.  The people who wrote the questions of SQuAD went
through a paragraph from its start to its end, so on a page of the school the number of lines above a question tells
where its answer stands (the look after stage 161).  A question that comes alone has no lines above it.

shuf8 -- the school text 1 of stage 145 (school8): the same pages in the same order, the same questions, but the
questions of every page stand in a random order.  shuf-probes.jsonl says where the answers stand (nth: the new place
of the question on its page; was: the place it had).

With --alone, the probes of alone8 of stage 162: writes alone-dev-probes.jsonl, its dev half marked the way
reader155.py takes the answers an epoch is chosen by.

    python -I text164.py --school school8 --probes school-probes.jsonl --out data [--alone alone-probes.jsonl]
"""
import argparse
import hashlib
import json
import os
import random
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage156"))
sys.path.insert(0, os.path.join(HERE, "..", "stage145"))
import text145 as T  # noqa: E402
from search156 import unescape  # noqa: E402

SIZE = T.TEST[1] - T.TEST[0]
OPEN = b"  <page>\n    <title>"
log = T.log


def pages_of(region, probes):
    """The pages of the taught part of a school text: (title, paragraph, [(id, question, answer)], n), and the id
    of the first page."""
    out, pos, k, first = [], 0, 0, None
    while region.startswith(OPEN, pos):
        end = region.index(T.TAIL, pos)
        a = pos + len(OPEN)
        b = region.index(b"</title>", a)
        title = unescape(region[a:b].decode())
        n = int(re.match(rb"\n    <id>(\d+)</id>", region[b + len(b"</title>"):]).group(1))
        first = n if first is None else first
        head = (T.HEAD % (T.escape(title), n, n)).encode()
        assert region.startswith(head, pos), "the head of a page is not as text145.py writes it"
        lines = region[pos + len(head):end].split(b"\n\n")
        asked, at = [], pos + len(head) + len(lines[0])
        for one in lines[1:]:
            p = probes[k]
            answer = p["obj"].encode()
            assert one.endswith(b" " + answer) and p["at"] == at + 2 + len(one) - len(answer) and p["nth"] == len(asked)
            asked.append((p["uuid"], one[:-len(answer) - 1].decode(), p["obj"]))
            at += 2 + len(one)
            k += 1
        out.append((title, lines[0].decode(), asked, len(asked)))
        pos = end + len(T.TAIL)
    assert k == len(probes) and not region[pos:].strip(b"\n"), "the pages and the probes do not agree"
    return out, first


def relation(pages, places):
    """The correlation of the place of a question on its page with the place of its answer in the paragraph (where
    the answer stands first)."""
    x, y = [], []
    for (_, text, asked, _), order in zip(pages, places):
        for (_, _, answer), nth in zip(asked, order):
            x.append(nth)
            y.append(text.find(answer) / max(len(text), 1))
    return float(np.corrcoef(np.array(x, dtype=float), np.array(y))[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--school", required=True, help="school8 of stage 145")
    ap.add_argument("--probes", required=True, help="school-probes.jsonl of stage 145")
    ap.add_argument("--alone", help="alone-probes.jsonl of stage 162")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    with open(args.school, "rb") as fh:
        school = fh.read()
    assert len(school) == 100 * T.MB
    with open(args.probes) as fh:
        probes = sorted((p for p in map(json.loads, fh) if p["split"] == "test"), key=lambda p: p["at"])
    region = school[T.TEST[0]:T.TEST[1]]
    pages, first = pages_of(region, probes)
    same, ps, used, count = T.region(pages, SIZE, first)
    assert same == region and count == len(pages) and [p["at"] for p in ps] == [p["at"] for p in probes], \
        "the pages written again are not the school text"
    rng = random.Random(164)
    mixed, was = [], []
    for title, text, asked, n in pages:
        order = list(range(len(asked)))
        rng.shuffle(order)
        mixed.append((title, text, [asked[i] for i in order], n))
        was.append(order)
    new, ps, used2, count = T.region(mixed, SIZE, first)
    assert used2 == used and count == len(pages) and len(ps) == len(probes)
    flat = [i for order in was for i in order]
    for p, i in zip(ps, flat):
        p.update(split="test", part="taught", was=i)
    text = school[:T.TEST[0]] + new
    assert len(text) == 100 * T.MB
    for p in ps:
        assert text[T.TEST[0] + p["at"]:T.TEST[0] + p["at"] + p["length"]] == p["obj"].encode()
        assert text[T.TEST[0] + p["at"] - 1:T.TEST[0] + p["at"]] == b" "
    assert sorted(p["uuid"] for p in ps) == sorted(p["uuid"] for p in probes)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "shuf8"), "wb") as fh:
        fh.write(text)
    with open(os.path.join(args.out, "shuf-probes.jsonl"), "w") as fh:
        for p in ps:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    log("shuf8: %d pages with %d questions (%d pages with two questions or more); %d questions stand at another place "
        "than they did; the place of a question and the place of its answer in the paragraph: correlation %.2f in "
        "the school text, %.2f here; %d bytes, the pages take %d of %d; sha256 %s" % (
            len(pages), len(ps), sum(len(p[2]) > 1 for p in pages),
            sum(p["nth"] != p["was"] for p in ps), relation(pages, [list(range(len(p[2]))) for p in pages]),
            relation(mixed, [list(range(len(p[2]))) for p in mixed]), len(text), used, SIZE,
            hashlib.sha256(text).hexdigest()))
    if args.alone:
        with open(args.alone) as fh:
            dev = [p for p in map(json.loads, fh) if p["part"] == "dev"]
        for p in dev:
            p.update(split="valid", in_passage=True)
        with open(os.path.join(args.out, "alone-dev-probes.jsonl"), "w") as fh:
            for p in dev:
                fh.write(json.dumps(p, ensure_ascii=False) + "\n")
        log("alone-dev-probes.jsonl: %d answers of the dev half of alone8, to choose an epoch by" % len(dev))


if __name__ == "__main__":
    main()
