"""Stage 169: the pages a search found second and third.  sole8 of stage 168 holds every real question alone under
the paragraph the search found first among all the paragraphs of SQuAD.  pick8-K is the same for the paragraph found
K-th (K = 2, 3, ...): enwik8 with its bytes 95..100 MB replaced by pages on which every real question (the dev half,
then the test half) stands alone under that paragraph -- the paragraph, the question, the answer.  The search is that
of text156.py (the way "all": BM25 over words, nothing tuned, the words of the title count), run again; the paragraph
it finds first must be the page of sole8, for every question.

pick-probes-K.jsonl says where the answers stand (cond: pickK; nth: the place the question has on its page in the
school; rank: K; found: the paragraph is the one of the question; inside: the answer stands in the paragraph as it is
written; score: the BM25 score of the paragraph; first: the score of the paragraph found first).

    python -I text169.py --train train-v1.1.json --dev dev-v1.1.json --enwik8 enwik8 --taken taken.jsonl \\
        --probes school-probes.jsonl --sole DIR_OF_SOLE8 --ranks 2 3 --out DIR
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage156"))
sys.path.insert(0, os.path.join(HERE, "..", "stage145"))
from text145 import HEAD, MB, TAIL, TEST, escape  # noqa: E402
import search156  # noqa: E402

SIZE = TEST[1] - TEST[0]
OPEN = b'<text xml:space="preserve">'
T0 = time.time()


def log(s):
    print("%s (%.0f s)" % (s, time.time() - T0), flush=True)


def paragraph_of(region, at):
    """The paragraph of the page of sole8 on which an answer stands at `at`."""
    a = region.rfind(OPEN, 0, at)
    assert a >= 0 and region.find(b"</text>", a, at) < 0
    begin = a + len(OPEN)
    return region[begin:region.find(b"\n\n", begin, at)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--enwik8", required=True)
    ap.add_argument("--taken", required=True)
    ap.add_argument("--probes", required=True, help="school-probes.jsonl of the school of stage 145")
    ap.add_argument("--sole", required=True, help="the folder with sole8 and sole-probes.jsonl of stage 168")
    ap.add_argument("--ranks", type=int, nargs="+", default=[2, 3])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    assert all(k >= 2 for k in args.ranks)
    valid, train, probes = search156.load(args)
    probes.sort(key=lambda p: (p["part"] != "dev", p["at"]))
    with open(args.enwik8, "rb") as fh:
        e8 = fh.read()
    assert len(e8) == 100 * MB
    with open(os.path.join(args.sole, "sole8"), "rb") as fh:
        sole = fh.read()[TEST[0]:TEST[1]]
    with open(os.path.join(args.sole, "sole-probes.jsonl")) as fh:
        first = {p["uuid"]: p for p in map(json.loads, fh)}
    assert len(first) == len(probes) and all(p["uuid"] in first for p in probes)
    home, question = {}, {}
    for i, page in enumerate(valid):
        for uuid, q, _ in page["asked"]:
            home[uuid], question[uuid] = i, q
    library = valid + train
    index = search156.Index(library, True)
    deep = max(args.ranks)
    order, score = {}, {}
    for p in probes:
        s = index.scores(question[p["uuid"]])
        o = np.lexsort((np.arange(index.n), -s))[:deep]  # search156.Index.find: the best first, ties: the earlier
        order[p["uuid"]], score[p["uuid"]] = [int(i) for i in o], [float(s[i]) for i in o]
        one = first[p["uuid"]]
        assert paragraph_of(sole, one["at"]) == library[o[0]]["text"].encode(), "the first found is not the page of sole8"
        assert one["found"] == (o[0] == home[p["uuid"]]) and one["part"] == p["part"]
    log("%d questions; the paragraph found first is the page of sole8 for every one of them" % len(probes))
    own = {p["uuid"]: (order[p["uuid"]].index(home[p["uuid"]]) if home[p["uuid"]] in order[p["uuid"]] else 99)
           for p in probes}
    held = {p["uuid"]: [p["obj"] in library[i]["text"] for i in order[p["uuid"]]] for p in probes}
    for part in ("dev", "test"):
        mine = [p["uuid"] for p in probes if p["part"] == part]
        log("the %s half, %d questions: the paragraph of the question is among the first %s found at %s %%; a "
            "paragraph with the answer in it at %s %%" % (
                part, len(mine), " / ".join(str(k) for k in range(1, deep + 1)),
                " / ".join("%.1f" % (100.0 * sum(own[u] < k for u in mine) / len(mine)) for k in range(1, deep + 1)),
                " / ".join("%.1f" % (100.0 * sum(any(held[u][:k]) for u in mine) / len(mine))
                           for k in range(1, deep + 1))))
    os.makedirs(args.out, exist_ok=True)
    for rank in args.ranks:
        out, rows, n = bytearray(), [], 1
        for p in probes:
            u = p["uuid"]
            found = library[order[u][rank - 1]]
            head = (HEAD % (escape(found["title"]), n, n)).encode() + found["text"].encode() + b"\n\n" + \
                question[u].encode() + b" "
            rows.append(dict(uuid=u, relation="squad", sub=p["sub"], obj=p["obj"], cond="pick%d" % rank, form="plain",
                             at=len(out) + len(head), length=p["length"], in_passage=True, in_subject=False,
                             nth=first[u]["nth"], split="test", part=p["part"], rank=rank,
                             found=bool(order[u][rank - 1] == home[u]), inside=bool(p["obj"] in found["text"]),
                             score=round(score[u][rank - 1], 4), first=round(score[u][0], 4)))
            out += head + p["obj"].encode() + TAIL
            n += 1
        assert len(out) <= SIZE, "the pages take %d bytes of %d" % (len(out), SIZE)
        text = e8[:TEST[0]] + bytes(out) + b"\n" * (SIZE - len(out))
        assert len(text) == 100 * MB
        for r in rows:
            assert text[TEST[0] + r["at"]:TEST[0] + r["at"] + r["length"]] == r["obj"].encode()
            assert text[TEST[0] + r["at"] - 1:TEST[0] + r["at"]] == b" "
        with open(os.path.join(args.out, "pick8-%d" % rank), "wb") as fh:
            fh.write(text)
        with open(os.path.join(args.out, "pick-probes-%d.jsonl" % rank), "w") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        log("pick8-%d: %d questions, each alone on the page a search found number %d for it (the dev half %d, the "
            "test half %d; the paragraph is the one of the question for %d, the answer stands in it for %d); %d "
            "bytes, the pages take %d of %d; sha256 %s" % (
                rank, len(rows), rank, sum(r["part"] == "dev" for r in rows), sum(r["part"] == "test" for r in rows),
                sum(r["found"] for r in rows), sum(r["inside"] for r in rows), len(text), len(out), SIZE,
                hashlib.sha256(text).hexdigest()))


if __name__ == "__main__":
    main()
