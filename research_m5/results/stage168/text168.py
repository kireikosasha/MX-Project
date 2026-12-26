"""Stage 168: the page a search found, the question alone.  In find8 of stage 156 the questions that found the same
paragraph stand on one page in the order they have in the school, so the place of a question on such a page still
says where its answer stands.  sole8 -- enwik8 with its bytes 95..100 MB replaced by pages on which every real
question (the dev half, then the test half) stands alone under the paragraph the search found for it among all the
paragraphs of SQuAD (the way "all" of find8): the paragraph, the question, the answer.  The pages are cut out of
find8 itself, so the search is not run again.

sole-probes.jsonl says where the answers stand (cond: sole; nth: the place the question has on its page in the
school; found: the paragraph is the one of the question; inside: the answer stands in the paragraph as it is
written).

    python -I text168.py --find find8 --probes find-probes.jsonl --out DIR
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

SIZE = TEST[1] - TEST[0]
OPEN = b'<text xml:space="preserve">'
T0 = time.time()


def log(s):
    print("%s (%.0f s)" % (s, time.time() - T0), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--find", required=True, help="find8 of stage 156")
    ap.add_argument("--probes", required=True, help="find-probes.jsonl of stage 156")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    with open(args.find, "rb") as fh:
        text = fh.read()
    assert len(text) == 100 * MB
    region = text[TEST[0]:TEST[1]]
    with open(args.probes) as fh:
        every = [json.loads(l) for l in fh]
    school = {p["uuid"]: p["nth"] for p in every if p["cond"] == "given"}
    probes = sorted((p for p in every if p["cond"] == "all"), key=lambda p: (p["part"] != "dev", p["at"]))
    assert len(school) == len(probes) and all(p["uuid"] in school for p in probes)
    out, rows, n = bytearray(), [], 1
    for p in probes:
        at = p["at"]
        a = region.rfind(OPEN, 0, at)
        assert a >= 0 and region.find(b"</text>", a, at) < 0, "the answer is not in the text of a page"
        begin = a + len(OPEN)
        end = region.find(b"\n\n", begin, at)
        assert end > begin, "no paragraph before the question"
        q = region.rfind(b"\n\n", begin, at) + 2
        question, answer = region[q:at - 1], region[at:at + p["length"]]
        assert region[at - 1:at] == b" " and answer == p["obj"].encode() and b"\n" not in question
        page = region.rfind(b"<page>", 0, a)
        t0 = region.index(b"<title>", page) + len(b"<title>")
        title = region[t0:region.index(b"</title>", t0)].decode()
        head = (HEAD % (title, n, n)).encode() + region[begin:end] + b"\n\n" + question + b" "
        rows.append(dict(uuid=p["uuid"], relation="squad", obj=p["obj"], cond="sole", form="plain",
                         at=len(out) + len(head), length=p["length"], in_passage=True, in_subject=False,
                         nth=school[p["uuid"]], split="test", part=p["part"], found=p["found"], inside=p["inside"]))
        out += head + answer + TAIL
        n += 1
    assert len(out) <= SIZE, (len(out), SIZE)
    new = text[:TEST[0]] + bytes(out) + b"\n" * (SIZE - len(out))
    assert len(new) == 100 * MB
    for r in rows:
        assert new[TEST[0] + r["at"]:TEST[0] + r["at"] + r["length"]] == r["obj"].encode()
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "sole8"), "wb") as fh:
        fh.write(new)
    with open(os.path.join(args.out, "sole-probes.jsonl"), "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    log("sole8: %d questions, each alone on the page a search found for it (the dev half %d, the test half %d; the "
        "paragraph is the one of the question for %d, the answer stands in it for %d); %d bytes, the pages take %d "
        "of %d; sha256 %s" % (
            len(rows), sum(r["part"] == "dev" for r in rows), sum(r["part"] == "test" for r in rows),
            sum(r["found"] for r in rows), sum(r["inside"] for r in rows), len(new), len(out), SIZE,
            hashlib.sha256(new).hexdigest()))


if __name__ == "__main__":
    main()
