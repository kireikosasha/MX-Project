"""Stage 158: the school of found pages, and the page the search puts second.

found8 -- enwik8 with its bytes 95..100 MB replaced by a taught part of found pages.  The questions are those of the
taught part of the school text 3 of stage 151 (school-probes-3.jsonl), in their order; each is written after the
paragraph the search of stage 156 (search156.py, unchanged: BM25 over words, no weights) finds for it among all the
paragraphs of SQuAD -- its own paragraph or not, with its answer either way.  Questions that found the same paragraph
stand on one page, up to five, as in stage 156; the pages go in until the region is full.  found-probes.jsonl says
where the answers stand (found: the paragraph is the one of the question; inside: the answer stands in it).

more8 -- the same for the questions of the valid megabyte of the school (the dev half, then the test half) and the
paragraph the search puts second: the page a device would go on to if it knew that the first one is not the one
(--ranks 2 3 adds the third; the pages of both do not fit in the 5 MB).  more-probes.jsonl: cond is "second" (or
"third").

find-dev-probes.jsonl -- the answers of the dev half of the way "all" of find8 of stage 156, written as the probes of
a dev part (so that a teaching can choose its epoch by the found pages too).

    python -I text158.py --train train-v1.1.json --dev dev-v1.1.json --enwik8 enwik8 --taken taken.jsonl \\
        --probes school-probes.jsonl --school-probes school-probes-3.jsonl --find-probes find-probes.jsonl --out data
"""
import argparse
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage156"))
sys.path.insert(0, os.path.join(HERE, "..", "stage145"))
from text145 import HEAD, MB, TAIL, TEST, escape  # noqa: E402
import search156  # noqa: E402
from text156 import pages_of  # noqa: E402

SIZE = TEST[1] - TEST[0]
RANKS = {2: "second", 3: "third"}
T0 = time.time()


def log(s):
    print("%s (%.0f s)" % (s, time.time() - T0), flush=True)


def write(out, rows, n, probes, where, library, home, question, cond, part, limit):
    """The pages of the questions probes (each after the paragraph where[uuid]) are added to out while they fit in
    limit bytes; rows gets where the answers stand.  Returns the number of the next page and how many pages went in."""
    count = 0
    for i, asked in pages_of(probes, where, library):
        found = library[i]
        page = bytearray((HEAD % (escape(found["title"]), n, n)).encode() + found["text"].encode())
        mine = []
        for k, p in enumerate(asked):
            page += b"\n\n" + question[p["uuid"]].encode() + b" "
            mine.append(dict(uuid=p["uuid"], relation="squad", sub=p["sub"], obj=p["obj"], cond=cond, form="plain",
                             at=len(out) + len(page), length=p["length"], in_passage=True, in_subject=False, nth=k,
                             split="test", part=part, found=bool(i == home[p["uuid"]]),
                             inside=bool(p["obj"] in found["text"]), article=bool(found["title"] == p["sub"]),
                             taught=bool(found["source"] == "train")))
            page += p["obj"].encode()
        page += TAIL
        if len(out) + len(page) > limit:
            break
        out += page
        rows += mine
        n += 1
        count += 1
    return n, count


def said(label, got, count, size):
    share = lambda key: 100.0 * sum(r[key] for r in got) / max(len(got), 1)
    return ("%s: %d questions on %d pages, %d bytes; the paragraph of the question for %.1f %%, a paragraph of its "
            "article for %.1f %%, a paragraph with the answer in it for %.1f %%" % (
                label, len(got), count, size, share("found"), share("article"), share("inside")))


def save(folder, name, e8, out, rows, probes_name):
    text = e8[:TEST[0]] + bytes(out) + b"\n" * (SIZE - len(out))
    assert len(text) == 100 * MB and len(out) <= SIZE
    for r in rows:
        assert text[TEST[0] + r["at"]:TEST[0] + r["at"] + r["length"]] == r["obj"].encode()
        assert text[TEST[0] + r["at"] - 1:TEST[0] + r["at"]] == b" "
    with open(os.path.join(folder, name), "wb") as fh:
        fh.write(text)
    with open(os.path.join(folder, probes_name), "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    log("%s: %d bytes, the pages take %d of %d; sha256 %s; %d answers in %s" % (
        name, len(text), len(out), SIZE, hashlib.sha256(text).hexdigest(), len(rows), probes_name))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--enwik8", required=True)
    ap.add_argument("--taken", required=True)
    ap.add_argument("--probes", required=True, help="school-probes.jsonl of the school of stage 145")
    ap.add_argument("--school-probes", required=True, help="the probes of the school text whose questions are taught")
    ap.add_argument("--find-probes", required=True, help="find-probes.jsonl of stage 156")
    ap.add_argument("--ranks", type=int, nargs="+", default=[2], choices=sorted(RANKS))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    valid, train, probes = search156.load(args)
    probes.sort(key=lambda p: p["at"])
    with open(args.school_probes) as fh:
        taught = [p for p in map(json.loads, fh) if p["split"] == "test"]
    taught.sort(key=lambda p: p["at"])
    with open(args.enwik8, "rb") as fh:
        e8 = fh.read()
    assert len(e8) == 100 * MB
    library = valid + train
    index = search156.Index(library, True)
    home, question = {}, {}
    for i, page in enumerate(library):
        for uuid, q, a in page["asked"]:
            home[uuid], question[uuid] = i, q
    for p in probes + taught:
        assert library[home[p["uuid"]]]["title"] == p["sub"] and p["obj"] in library[home[p["uuid"]]]["text"]
    os.makedirs(args.out, exist_ok=True)

    where = {p["uuid"]: int(index.find(question[p["uuid"]], 1)[0]) for p in taught}
    out, rows = bytearray(), []
    _, count = write(out, rows, 1, taught, where, library, home, question, "found", "taught", SIZE)
    log(said("found8, the questions of %s (%d of them)" % (os.path.basename(args.school_probes), len(taught)), rows,
             count, len(out)))
    save(args.out, "found8", e8, out, rows, "found-probes.jsonl")

    top = {p["uuid"]: index.find(question[p["uuid"]], max(args.ranks)) for p in probes}
    out, rows, n = bytearray(), [], 1
    for rank in args.ranks:
        for part in ("dev", "test"):
            mine = [p for p in probes if p["part"] == part]
            start, before = len(out), len(rows)
            n, count = write(out, rows, n, mine, {p["uuid"]: int(top[p["uuid"]][rank - 1]) for p in mine}, library,
                             home, question, RANKS[rank], part, SIZE)
            assert len(rows) - before == len(mine), "the pages of the %s paragraph do not fit" % RANKS[rank]
            log(said("more8, the %s paragraph, the %s half" % (RANKS[rank], part), rows[before:], count,
                     len(out) - start))
    for r in rows:
        r["rank"] = 2 if r["cond"] == "second" else 3
    save(args.out, "more8", e8, out, rows, "more-probes.jsonl")

    with open(args.find_probes) as fh:
        dev = [p for p in map(json.loads, fh) if p["cond"] == "all" and p["part"] == "dev"]
    assert len(dev) == sum(p["part"] == "dev" for p in probes)
    with open(os.path.join(args.out, "find-dev-probes.jsonl"), "w") as fh:
        for p in dev:
            fh.write(json.dumps(dict(p, split="valid", in_passage=True), ensure_ascii=False) + "\n")
    log("find-dev-probes.jsonl: %d answers of the dev half of find8, the page found among all of SQuAD" % len(dev))


if __name__ == "__main__":
    main()
