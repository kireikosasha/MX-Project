"""Stage 162: the question alone.  In the school a page holds up to five questions, and a question that is not the
first on its page is read below the questions and the answers of people.  alone8 -- enwik8 with its bytes 95..100 MB
replaced by pages on which every real question of the valid megabyte of the school (the dev half, then the test half)
stands alone: the paragraph, the question, the answer.  The pages are cut out of the school text itself, so nothing
else is needed.

alone-probes.jsonl says where the answers stand (cond: alone; nth: the place the question has on its page in the
school).

    python -I text162.py --school school8 --probes school-probes.jsonl --out DIR
"""
import argparse
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage145"))
from text145 import HEAD, MB, TAIL, TEST  # noqa: E402

VALID = (90 * MB, 91 * MB)
SIZE = TEST[1] - TEST[0]
OPEN = b'<text xml:space="preserve">'
T0 = time.time()


def log(s):
    print("%s (%.0f s)" % (s, time.time() - T0), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--school", required=True, help="the school text of stage 145 (the real questions in 90..91 MB)")
    ap.add_argument("--probes", required=True, help="school-probes.jsonl of the school of stage 145")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    with open(args.school, "rb") as fh:
        text = fh.read()
    assert len(text) == 100 * MB
    valid = text[VALID[0]:VALID[1]]
    with open(args.probes) as fh:
        probes = [p for p in map(json.loads, fh) if p["split"] == "valid"]
    probes = sorted(probes, key=lambda p: (p["part"] != "dev", p["at"]))
    out, rows, n = bytearray(), [], 1
    for p in probes:
        at = p["at"]
        a = valid.rfind(OPEN, 0, at)
        assert a >= 0 and valid.find(b"</text>", a, at) < 0, "the answer is not in the text of a page"
        begin = a + len(OPEN)
        end = valid.find(b"\n\n", begin, at)
        assert end > begin, "no paragraph before the question"
        q = valid.rfind(b"\n\n", begin, at) + 2
        question, answer = valid[q:at - 1], valid[at:at + p["length"]]
        assert valid[at - 1:at] == b" " and answer == p["obj"].encode() and b"\n" not in question
        page = valid.rfind(b"<page>", 0, a)
        t0 = valid.index(b"<title>", page) + len(b"<title>")
        title = valid[t0:valid.index(b"</title>", t0)].decode()
        head = (HEAD % (title, n, n)).encode() + valid[begin:end] + b"\n\n" + question + b" "
        rows.append(dict(uuid=p["uuid"], relation="squad", sub=p["sub"], obj=p["obj"], cond="alone", form="plain",
                         at=len(out) + len(head), length=p["length"], in_passage=True, in_subject=False,
                         nth=p["nth"], split="test", part=p["part"]))
        out += head + answer + TAIL
        n += 1
    assert len(out) <= SIZE, (len(out), SIZE)
    new = text[:TEST[0]] + bytes(out) + b"\n" * (SIZE - len(out))
    assert len(new) == 100 * MB
    for r in rows:
        assert new[TEST[0] + r["at"]:TEST[0] + r["at"] + r["length"]] == r["obj"].encode()
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "alone8"), "wb") as fh:
        fh.write(new)
    with open(os.path.join(args.out, "alone-probes.jsonl"), "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    log("alone8: %d questions, each alone on its page (the dev half %d, the test half %d); %d bytes, the pages take %d "
        "of %d; sha256 %s" % (len(rows), sum(r["part"] == "dev" for r in rows), sum(r["part"] == "test" for r in rows),
                              len(new), len(out), SIZE, hashlib.sha256(new).hexdigest()))


if __name__ == "__main__":
    main()
