"""Stage 145: the text of a school of real questions.  SQuAD v1.1 (Rajpurkar et al., 2016): paragraphs of Wikipedia,
questions people asked about them, and the answers as pieces of the paragraph.  A page of the school is a paragraph
and, after it, up to --per of its questions, each followed by its answer:

    <paragraph>

    <question> <answer>

    <question> <answer>

The layout is that of facts8 of stage 139 and school8 of stage 142: enwik8 with its bytes 95..100 MB replaced by
paragraphs of the training set of SQuAD (the taught part) and its bytes 90..91 MB by paragraphs of the dev set of
SQuAD: the articles of the dev set are put into two groups, the first 500 KB hold paragraphs of one group (the part
an epoch is chosen by, "dev"), the other 500 KB paragraphs of the other group (the test of the stage, "test").
Articles whose title is a subject of a fact of stage 139 are left out.

    python -I text145.py --train train-v1.1.json --dev dev-v1.1.json --enwik8 enwik8 --taken ../stage139/data/probes.jsonl --out data
"""
import argparse
import hashlib
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MB = 10 ** 6
TRAIN, VALID, TEST = 90 * MB, (90 * MB, 91 * MB), (95 * MB, 100 * MB)
HEAD = ('  <page>\n    <title>%s</title>\n    <id>%d</id>\n    <revision>\n      <id>%d</id>\n'
        '      <timestamp>2006-03-03T00:00:00Z</timestamp>\n      <contributor>\n        <username>Probe</username>\n'
        '        <id>1</id>\n      </contributor>\n      <text xml:space="preserve">')
TAIL = b'</text>\n    </revision>\n  </page>\n'
T0 = time.time()


def log(s):
    print("%s (%.0f s)" % (s, time.time() - T0), flush=True)


def escape(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def line(s):
    return escape(" ".join(s.split()))


def paragraphs(path, taken, per):
    """(title, paragraph, [(id, question, answer)]) for the paragraphs of a file of SQuAD; the answer of a question
    is its first one; a question is kept if its answer stands in the paragraph after the spaces are made single."""
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)["data"]
    out, left, dropped = [], 0, 0
    for article in data:
        title = article["title"].replace("_", " ")
        if title in taken:
            left += 1
            continue
        for p in article["paragraphs"]:
            text = line(p["context"])
            asked = []
            for q in p["qas"]:
                question, answer = line(q["question"]), line(q["answers"][0]["text"])
                if answer and question and answer in text:
                    asked.append((q["id"], question, answer))
                else:
                    dropped += 1
            if asked:
                out.append((title, text, asked[:per], len(asked)))
    return out, len(data), left, dropped


def region(pages, size, first_id):
    """Pages in the given order until the region is full.  Returns the bytes, where the answers stand, how many
    bytes the pages take and how many pages went in."""
    out, probes, n = bytearray(), [], first_id
    for title, text, asked, _ in pages:
        page = bytearray((HEAD % (escape(title), n, n)).encode() + text.encode())
        mine = []
        for k, (uuid, question, answer) in enumerate(asked):
            page += b"\n\n" + question.encode() + b" "
            mine.append(dict(uuid=uuid, relation="squad", sub=title, obj=answer, cond="squad", form="plain",
                             at=len(out) + len(page), length=len(answer.encode()), in_passage=True, in_subject=False,
                             nth=k))
            page += answer.encode()
        page += TAIL
        if len(out) + len(page) > size:
            break
        out += page
        probes += mine
        n += 1
    return bytes(out) + b"\n" * (size - len(out)), probes, len(out), n - first_id


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--enwik8", required=True)
    ap.add_argument("--taken", required=True, help="probes.jsonl of stage 139: its subjects are left out")
    ap.add_argument("--per", type=int, default=5, help="questions of a paragraph at most")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rng = random.Random(145)
    with open(args.taken) as fh:
        taken = {json.loads(l)["sub"] for l in fh}
    with open(args.enwik8, "rb") as fh:
        e8 = fh.read()
    assert len(e8) == 100 * MB
    parts, probes = {}, []

    def tell(name, part, pages, ps, used, n, size):
        words = sorted(len(p["obj"].split()) for p in ps)
        log("%s, %s: %d articles, %d paragraphs with %d questions to take from; %d pages with %d questions went in, %d "
            "bytes of %d; the answers: %.1f %% of one word, the middle one of %d words" % (
                name, part, len({p[0] for p in pages}), len(pages), sum(p[3] for p in pages), n, len(ps), used, size,
                100.0 * sum(w == 1 for w in words) / len(words), words[len(words) // 2]))

    pages, articles, left, dropped = paragraphs(args.dev, taken, args.per)
    log("%s: %d articles (%d left out: a subject of stage 139), %d questions dropped: the answer is not in the "
        "paragraph as written" % (os.path.basename(args.dev), articles, left, dropped))
    titles = sorted({p[0] for p in pages})
    rng.shuffle(titles)
    first = set(titles[:len(titles) // 2])
    half, valid = (VALID[1] - VALID[0]) // 2, b""
    for part, group in (("dev", [p for p in pages if p[0] in first]), ("test", [p for p in pages if p[0] not in first])):
        rng.shuffle(group)
        text, ps, used, n = region(group, half, 1 + len(probes))
        for p in ps:
            p.update(split="valid", part=part, at=p["at"] + len(valid))
        valid += text
        probes += ps
        tell("valid", part, group, ps, used, n, half)
    parts["valid"] = valid
    pages, articles, left, dropped = paragraphs(args.train, taken, args.per)
    log("%s: %d articles (%d left out: a subject of stage 139), %d questions dropped: the answer is not in the "
        "paragraph as written" % (os.path.basename(args.train), articles, left, dropped))
    rng.shuffle(pages)
    parts["test"], ps, used, n = region(pages, TEST[1] - TEST[0], 100000)
    for p in ps:
        p.update(split="test", part="taught")
    probes += ps
    tell("test", "taught", pages, ps, used, n, TEST[1] - TEST[0])
    text = e8[:TRAIN] + parts["valid"] + e8[VALID[1]:TEST[0]] + parts["test"]
    assert len(text) == 100 * MB and text[:TRAIN] == e8[:TRAIN]
    for p in probes:  # the bytes of the answer stand where the record says, and a point is there
        lo = VALID[0] if p["split"] == "valid" else TEST[0]
        assert text[lo + p["at"]:lo + p["at"] + p["length"]] == p["obj"].encode()
        assert text[lo + p["at"] - 1:lo + p["at"]] == b" "
    assert not ({p["sub"] for p in probes} & taken)
    subs = {part: {p["sub"] for p in probes if p["part"] == part} for part in ("dev", "test", "taught")}
    assert not (subs["dev"] & subs["test"]) and not (subs["dev"] & subs["taught"]) and not (subs["test"] & subs["taught"])
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "school8"), "wb") as fh:
        fh.write(text)
    with open(os.path.join(args.out, "school-probes.jsonl"), "w") as fh:
        for p in probes:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    log("school8: %d bytes, sha256 %s; %d answers in school-probes.jsonl" % (
        len(text), hashlib.sha256(text).hexdigest(), len(probes)))


if __name__ == "__main__":
    main()
