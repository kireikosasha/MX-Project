"""Stage 189: pages of one's own.  A file of pages and questions that anybody writes becomes a text the device can
read: own8 -- enwik8 with its bytes 95..100 MB replaced by the pages, every question alone under its page in the
layout of alone8 (stage 162): the paragraph, the question, the place of the answer.  At the place of the answer
stands one hyphen: the device answers from what stands before that place, so nothing of an answer is on the page
after the question.

The file of pages is JSON, a list:

    [{"title": "A name of the page", "text": "The page: one or more paragraphs.",
      "questions": ["A question?", {"q": "Another question?", "a": ["an answer to compare with", "another form"]}]}]

The device sees the last 256 words before the answer.  A page that is longer with its question is read in pieces of
at most --piece words that overlap by half; every piece gets the question, and show189.py puts the pieces of a
question together.  After the pages the region is filled with one letter: a run the device takes for no word, so
no states are kept there.

    python -I text189.py --pages pages.json --enwik8 enwik8 --out DIR
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage145"))
from text145 import HEAD, MB, TAIL, TEST, line  # noqa: E402

SIZE = TEST[1] - TEST[0]
WINDOW = 256  # point141.CANDS
WORD = re.compile(rb"[0-9A-Za-z\x80-\xff]+")  # point141.IS_WORD
PLACE = "-"  # what stands at the place of the answer
FILL = b"a"
T0 = time.time()


def log(s):
    print("%s (%.0f s)" % (s, time.time() - T0), flush=True)


def words(s):
    return len(WORD.findall(s.encode()))


def pieces(text, room, piece):
    """The page as it is when it fits the room (in words of the device); else its pieces of at most `piece` words
    of the device, cut at spaces, each beginning half a piece after the one before."""
    if words(text) <= room:
        return [text]
    piece = max(min(piece, room), 2)
    tokens, out, a = text.split(" "), [], 0
    while a < len(tokens):
        b, n = a, 0
        while b < len(tokens) and n + words(tokens[b]) <= piece:
            n += words(tokens[b])
            b += 1
        b = max(b, a + 1)
        out.append(" ".join(tokens[a:b]))
        if b >= len(tokens):
            break
        half, c = 0, a
        while c < b - 1 and half + words(tokens[c]) <= piece // 2:
            half += words(tokens[c])
            c += 1
        a = max(c, a + 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", required=True, help="the JSON file of pages and questions")
    ap.add_argument("--enwik8", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--piece", type=int, default=200, help="the words of a piece of a long page at most")
    args = ap.parse_args()
    with open(args.pages, encoding="utf-8") as fh:
        pages = json.load(fh)
    assert isinstance(pages, list) and pages, "the file of pages is a list of pages"
    with open(args.enwik8, "rb") as fh:
        e8 = fh.read()
    assert len(e8) == 100 * MB
    out, probes, asked, n, cut = bytearray(), [], [], 1, 0
    for k, page in enumerate(pages):
        title = line(str(page.get("title") or "Page %d" % (k + 1)))
        text = line(str(page["text"]))
        assert text, "page %d has no text" % (k + 1)
        for j, q in enumerate(page["questions"]):
            if isinstance(q, str):
                q = dict(q=q)
            question = line(str(q["q"]))
            assert question, "a question of page %d is empty" % (k + 1)
            answers = q.get("a") or []
            answers = [answers] if isinstance(answers, str) else list(answers)
            uuid = "own-%d-%d" % (k + 1, j + 1)
            parts = pieces(text, WINDOW - words(question) - 1, args.piece)
            cut += len(parts) > 1
            asked.append(dict(uuid=uuid, page=k + 1, title=str(page.get("title") or "Page %d" % (k + 1)),
                              question=str(q["q"]), answers=[" ".join(str(a).split()) for a in answers],
                              pieces=len(parts)))
            for i, part in enumerate(parts):
                head = (HEAD % (title, n, n)).encode() + part.encode() + b"\n\n" + question.encode() + b" "
                probes.append(dict(uuid="%s.%d" % (uuid, i + 1), relation="own", sub=title, obj=PLACE, cond="own",
                                   form="plain", at=len(out) + len(head), length=len(PLACE), in_passage=False,
                                   in_subject=False, nth=0, split="test", part="test"))
                out += head + PLACE.encode() + TAIL
                n += 1
    assert len(out) + 2 <= SIZE, "the pages take %d bytes, the region holds %d" % (len(out), SIZE)
    new = e8[:TEST[0]] + bytes(out) + FILL * (SIZE - len(out) - 1) + b"\n"
    assert len(new) == 100 * MB
    for p in probes:
        assert new[TEST[0] + p["at"]:TEST[0] + p["at"] + p["length"]] == PLACE.encode()
        assert new[TEST[0] + p["at"] - 1:TEST[0] + p["at"]] == b" "
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "own8"), "wb") as fh:
        fh.write(new)
    with open(os.path.join(args.out, "own-probes.jsonl"), "w") as fh:
        for p in probes:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    with open(os.path.join(args.out, "own-asked.json"), "w") as fh:
        json.dump(asked, fh, ensure_ascii=False, indent=1)
    log("own8: %d questions on %d pages, %d copies of a page (%d questions have a page longer than the window and "
        "are read in pieces); the pages take %d bytes of %d; sha256 %s" % (
            len(asked), len(pages), len(probes), cut, len(out), SIZE, hashlib.sha256(new).hexdigest()))


if __name__ == "__main__":
    main()
