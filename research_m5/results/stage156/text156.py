"""Stage 156: the real questions with the page found by a search instead of the page given.  The questions are those
of the valid megabyte of the school of stage 145 (school-probes.jsonl: the dev half and the test half).  For every
question search156.py finds one paragraph of SQuAD (BM25 over words, no weights; the words of the title of the
article count), and the question is written after the paragraph that was found, as a page of the school:

    <the paragraph that was found>

    <question> <answer>

Questions that found the same paragraph stand on one page, up to five of them, in the order they have in the school
(when the search is right for all the questions of a page, the page is the page of the school).  Three ways:

    given   the paragraph of the question itself (the control: the pages of the school again)
    all     the paragraph found among all the paragraphs of SQuAD (the dev set and the training set)
    valid   the paragraph found among the paragraphs of the articles of the dev set

The text is enwik8 with its bytes 95..100 MB replaced by the pages: given, all, valid; in each the dev half, then the
test half.  find-probes.jsonl says where every answer stands (cond is the way; found: the paragraph is the one of the
question; inside: the answer stands in the paragraph that was found as it is written).

    python -I text156.py --train train-v1.1.json --dev dev-v1.1.json --enwik8 enwik8 --taken taken.jsonl \\
                         --probes school-probes.jsonl --out data
"""
import argparse
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "stage145"))
from text145 import HEAD, MB, TAIL, TEST, escape  # noqa: E402
import search156  # noqa: E402

PER = 5
T0 = time.time()


def log(s):
    print("%s (%.0f s)" % (s, time.time() - T0), flush=True)


def pages_of(probes, where, pages):
    """The questions in their order, each on a page of the paragraph where[uuid]; a page holds up to PER questions."""
    out, last = [], {}
    for p in probes:
        i = where[p["uuid"]]
        if i not in last or len(out[last[i]][1]) >= PER:
            last[i] = len(out)
            out.append((i, []))
        out[last[i]][1].append(p)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--enwik8", required=True)
    ap.add_argument("--taken", required=True)
    ap.add_argument("--probes", required=True, help="school-probes.jsonl of the school of stage 145")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    valid, train, probes = search156.load(args)
    probes.sort(key=lambda p: p["at"])
    with open(args.enwik8, "rb") as fh:
        e8 = fh.read()
    assert len(e8) == 100 * MB
    home, question = {}, {}
    for i, page in enumerate(valid):
        for uuid, q, a in page["asked"]:
            home[uuid], question[uuid] = i, q
    for p in probes:
        assert valid[home[p["uuid"]]]["title"] == p["sub"] and p["obj"] in valid[home[p["uuid"]]]["text"]
    ways = (("given", valid, None), ("all", valid + train, search156.Index(valid + train, True)),
            ("valid", valid, search156.Index(valid, True)))
    out, rows, n = bytearray(), [], 1
    for way, library, index in ways:
        for part in ("dev", "test"):
            mine = [p for p in probes if p["part"] == part]
            where = {p["uuid"]: home[p["uuid"]] if index is None else int(index.find(question[p["uuid"]], 1)[0])
                     for p in mine}
            start, count = len(out), 0
            for i, asked in pages_of(mine, where, library):
                found = library[i]
                page = bytearray((HEAD % (escape(found["title"]), n, n)).encode() + found["text"].encode())
                for k, p in enumerate(asked):
                    page += b"\n\n" + question[p["uuid"]].encode() + b" "
                    rows.append(dict(uuid=p["uuid"], relation="squad", sub=p["sub"], obj=p["obj"], cond=way, form="plain",
                                     at=len(out) + len(page), length=p["length"], in_passage=True, in_subject=False,
                                     nth=k, split="test", part=part, found=bool(found is valid[home[p["uuid"]]]),
                                     inside=bool(p["obj"] in found["text"]), article=bool(found["title"] == p["sub"]),
                                     taught=bool(found["source"] == "train")))
                    page += p["obj"].encode()
                page += TAIL
                out += page
                n += 1
                count += 1
            got = [r for r in rows if r["cond"] == way and r["part"] == part]
            log("%s, the %s half: %d questions on %d pages, %d bytes; the paragraph of the question was found for "
                "%.1f %%, a paragraph of its article for %.1f %%, a paragraph with the answer in it for %.1f %%; a "
                "taught paragraph for %.1f %%" % (
                    way, part, len(got), count, len(out) - start, 100.0 * sum(r["found"] for r in got) / len(got),
                    100.0 * sum(r["article"] for r in got) / len(got), 100.0 * sum(r["inside"] for r in got) / len(got),
                    100.0 * sum(r["taught"] for r in got) / len(got)))
    size = TEST[1] - TEST[0]
    assert len(out) <= size, "the pages take %d bytes of %d" % (len(out), size)
    text = e8[:TEST[0]] + bytes(out) + b"\n" * (size - len(out))
    assert len(text) == 100 * MB and text[:TEST[0]] == e8[:TEST[0]]
    for r in rows:
        assert text[TEST[0] + r["at"]:TEST[0] + r["at"] + r["length"]] == r["obj"].encode()
        assert text[TEST[0] + r["at"] - 1:TEST[0] + r["at"]] == b" "
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "find8"), "wb") as fh:
        fh.write(text)
    with open(os.path.join(args.out, "find-probes.jsonl"), "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    log("find8: %d bytes, the pages take %d of %d; sha256 %s; %d answers in find-probes.jsonl" % (
        len(text), len(out), size, hashlib.sha256(text).hexdigest(), len(rows)))


if __name__ == "__main__":
    main()
