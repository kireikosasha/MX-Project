"""Stage 161: a page with exercises.  In the layout of the school a page holds up to five questions, and a question
that is not the first on its page is read with the questions and the answers above it; alone on its page it is read
worse (the look after stage 159).  Here the lines above a question are made by the machine: holes (text160.py of
stage 160) cut out of the sentences of the same paragraph, with no knowledge of the question.

study8 -- enwik8 with its bytes 95..100 MB replaced by pages: every question of the test half of the valid megabyte
alone on its page, twice:

    alone   the paragraph, the question
    holes   the paragraph, up to four holes of the paragraph with their answers, the question

The holes of a paragraph are made once and are the same for all its questions.  study-probes.jsonl says where the
answers stand (cond is the way; nth: the place the question has on its page in the school; holes: how many holes
stand above it; hit: a hole has the answer of the question, or a part of it, or holds it, as its own answer).

    python -I text161.py --train train-v1.1.json --dev dev-v1.1.json --enwik8 enwik8 --taken taken.jsonl \\
                         --probes school-probes.jsonl --out data
"""
import argparse
import hashlib
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
for stage in ("stage160", "stage156", "stage145"):
    sys.path.insert(0, os.path.join(HERE, "..", stage))
from text145 import HEAD, MB, TAIL, TEST, escape  # noqa: E402
import search156  # noqa: E402
import text160  # noqa: E402

SIZE = TEST[1] - TEST[0]
CONDS = ("alone", "holes")
PER = 4
T0 = time.time()


def log(s):
    print("%s (%.0f s)" % (s, time.time() - T0), flush=True)


def page_of(title, n, text, above, q, answer):
    head = (HEAD % (escape(title), n, n)).encode() + text.encode()
    for hq, ha in above:
        head += b"\n\n" + hq.encode() + b" " + ha.encode()
    head += b"\n\n" + q.encode() + b" "
    return head, head + answer.encode() + TAIL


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
    probes = sorted((p for p in probes if p["part"] == "test"), key=lambda p: p["at"])
    with open(args.enwik8, "rb") as fh:
        e8 = fh.read()
    assert len(e8) == 100 * MB
    home, question = {}, {}
    for i, page in enumerate(valid):
        for uuid, q, a in page["asked"]:
            home[uuid], question[uuid] = i, q
    rng = random.Random(161)
    holes = {}
    for i in sorted({home[p["uuid"]] for p in probes}):
        holes[i] = [(q, a) for q, a, _ in text160.asked_of(valid[i]["text"], rng, PER)]
    out, rows, n = bytearray(), [], 1
    for cond in CONDS:
        for p in probes:
            page = valid[home[p["uuid"]]]
            assert page["title"] == p["sub"] and p["obj"] in page["text"]
            above = holes[home[p["uuid"]]] if cond == "holes" else []
            head, whole = page_of(page["title"], n, page["text"], above, question[p["uuid"]], p["obj"])
            hit = any(a == p["obj"] or a in p["obj"] or p["obj"] in a for _, a in holes[home[p["uuid"]]])
            rows.append(dict(uuid=p["uuid"], relation="squad", sub=p["sub"], obj=p["obj"], cond=cond, form="plain",
                             at=len(out) + len(head), length=len(p["obj"].encode()), in_passage=True,
                             in_subject=False, nth=p["nth"], split="test", part="test", holes=len(above), hit=hit))
            out += whole
            n += 1
    assert len(out) <= SIZE, (len(out), SIZE)
    text = e8[:TEST[0]] + bytes(out) + b"\n" * (SIZE - len(out))
    assert len(text) == 100 * MB
    for r in rows:
        assert text[TEST[0] + r["at"]:TEST[0] + r["at"] + r["length"]] == r["obj"].encode()
        assert text[TEST[0] + r["at"] - 1:TEST[0] + r["at"]] == b" "
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "study8"), "wb") as fh:
        fh.write(text)
    with open(os.path.join(args.out, "study-probes.jsonl"), "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    mine = [r for r in rows if r["cond"] == "holes"]
    count = [sum(r["holes"] == k for r in mine) for k in range(PER + 1)]
    log("study8: %d questions of the test half, two pages each, over %d paragraphs; holes above a question: %s; a hole "
        "has the answer of the question (or a part of it, or holds it) at %d questions; %d bytes, the pages take %d of "
        "%d; sha256 %s" % (
            len(probes), len(holes), ", ".join("%d at %d" % (k, c) for k, c in enumerate(count) if c),
            sum(r["hit"] for r in mine), len(text), len(out), SIZE, hashlib.sha256(text).hexdigest()))
    for r in mine[:3]:
        a = TEST[0] + r["at"]
        log("an example: ...%s| %s" % (text[text.rfind(b"\n\n", 0, text.rfind(b"\n\n", 0, text.rfind(b"\n\n", 0, a)))
                                            :a].decode("utf-8", "replace").replace("\n\n", " || "), r["obj"]))


if __name__ == "__main__":
    main()
