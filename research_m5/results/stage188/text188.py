"""Stage 188: questions of other people.  The device was taught on the questions of SQuAD only.  Here the questions
of five other sets stand alone under their paragraphs, in the layout of alone8 of stage 162: the paragraph, the
question, the answer.  The sets are the development files of the MRQA 2019 shared task (extractive: the answer is a
span of the paragraph), taken as they are published:

    RelationExtraction      sentences of Wikipedia, questions made from templates of relations (zsRE)
    NaturalQuestionsShort   paragraphs of Wikipedia, queries people typed into a search engine
    DROP                    paragraphs of Wikipedia (sport, history), questions that ask to compare and to count
    HotpotQA                two paragraphs of Wikipedia, questions that need both
    BioASQ                  abstracts of biomedical papers -- not Wikipedia

A question goes in if an answer of its list stands in the paragraph (spaces made single, as text145 does) and the
whole paragraph with the question lies inside the window of the device: at most 256 words (point141.CANDS; a word is
a run of letters, digits and bytes above 127, counted on the page as it is written, with its entities).  Of the
questions that can go in, at most --most of a set are taken in a random order (a seed a set); every tenth of them is
the dev part (a trial reads only it), the others are the test part.  The title of a page is the name of its set.

other8-1, other8-2 -- enwik8 with its bytes 95..100 MB replaced by such pages; other-probes-1.jsonl,
other-probes-2.jsonl say where the answers stand (cond: the set); gold.json holds every answer of the list of a
question (the id of the question -> the strings).

    python -I text188.py --sets FOLDER --enwik8 enwik8 --out DIR
"""
import argparse
import gzip
import hashlib
import json
import os
import random
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage145"))
from text145 import HEAD, MB, TAIL, TEST, escape, line  # noqa: E402

SIZE = TEST[1] - TEST[0]
WINDOW = 256  # point141.CANDS
WORD = re.compile(rb"[0-9A-Za-z\x80-\xff]+")  # point141.IS_WORD
SETS = (("RelationExtraction", "re"), ("NaturalQuestionsShort", "nq"), ("DROP", "drop"), ("HotpotQA", "hotpot"),
        ("BioASQ", "bio"))
TEXTS = ((1, ("re", "nq", "drop")), (2, ("hotpot", "bio")))
T0 = time.time()


def log(s):
    print("%s (%.0f s)" % (s, time.time() - T0), flush=True)


def words(s):
    return len(WORD.findall(s.encode()))


def questions(path):
    """(id, paragraph, question, the answer that stands in the paragraph, all the answers) of a file of MRQA, in the
    order of the file; and why the others are left out."""
    out, lost, seen = [], {}, set()
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for row in map(json.loads, fh):
            if "header" in row:
                continue
            text = line(row["context"])
            for q in row["qas"]:
                question = line(q["question"])
                listed = [" ".join(a.split()) for a in q["answers"]]
                stands = [line(a) for a in listed if a and line(a) in text]
                if q["qid"] in seen:
                    why = "the id is there already"
                elif not question or not stands:
                    why = "no answer of the list stands in the paragraph"
                elif words(text) + words(question) > WINDOW:
                    why = "the paragraph with the question is longer than the window"
                else:
                    seen.add(q["qid"])
                    out.append((q["qid"], text, question, stands[0], [a for a in listed if a]))
                    continue
                lost[why] = lost.get(why, 0) + 1
    return out, lost


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", required=True, help="the folder with NAME.jsonl.gz of the MRQA development sets")
    ap.add_argument("--enwik8", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--most", type=int, default=1500, help="the questions of a set at most")
    ap.add_argument("--seed", type=int, default=188)
    args = ap.parse_args()
    with open(args.enwik8, "rb") as fh:
        e8 = fh.read()
    assert len(e8) == 100 * MB
    os.makedirs(args.out, exist_ok=True)
    taken, gold = {}, {}
    for k, (name, short) in enumerate(SETS):
        path = os.path.join(args.sets, name + ".jsonl.gz")
        with open(path, "rb") as fh:
            digest = hashlib.sha256(fh.read()).hexdigest()
        can, lost = questions(path)
        random.Random(args.seed + k).shuffle(can)
        taken[short] = [(name, "dev" if i % 10 == 0 else "test") + row for i, row in enumerate(can[:args.most])]
        w = sorted(words(row[1]) for row in can)
        log("%s (%s): %d questions can go in, %d are taken (dev %d, test %d); left out: %s; a paragraph that can go "
            "in has %d words in the middle; sha256 of the file %s" % (
                name, short, len(can), len(taken[short]), sum(r[1] == "dev" for r in taken[short]),
                sum(r[1] == "test" for r in taken[short]),
                "; ".join("%s %d" % kv for kv in sorted(lost.items())) or "none", w[len(w) // 2] if w else 0, digest))
    for number, shorts in TEXTS:
        rows = [(short,) + row for short in shorts for row in taken[short]]
        rows.sort(key=lambda r: r[2] != "dev")  # the dev part first, the sets in their order inside a part
        out, probes = bytearray(), []
        for n, (short, name, part, uuid, text, question, answer, listed) in enumerate(rows, 1):
            assert uuid not in gold, uuid
            gold[uuid] = listed
            head = (HEAD % (escape(name), n, n)).encode() + text.encode() + b"\n\n" + question.encode() + b" "
            probes.append(dict(uuid=uuid, relation=name, sub=name, obj=answer, cond=short, form="plain",
                               at=len(out) + len(head), length=len(answer.encode()), in_passage=True,
                               in_subject=False, nth=0, split="test", part=part))
            out += head + answer.encode() + TAIL
        assert len(out) <= SIZE, (number, len(out), SIZE)
        new = e8[:TEST[0]] + bytes(out) + b"\n" * (SIZE - len(out))
        assert len(new) == 100 * MB
        for p in probes:
            assert new[TEST[0] + p["at"]:TEST[0] + p["at"] + p["length"]] == p["obj"].encode()
        with open(os.path.join(args.out, "other8-%d" % number), "wb") as fh:
            fh.write(new)
        with open(os.path.join(args.out, "other-probes-%d.jsonl" % number), "w") as fh:
            for p in probes:
                fh.write(json.dumps(p, ensure_ascii=False) + "\n")
        log("other8-%d: %s; %d questions, each alone on its page (dev %d, test %d); %d bytes, the pages take %d of "
            "%d; sha256 %s" % (number, ", ".join(shorts), len(probes), sum(p["part"] == "dev" for p in probes),
                               sum(p["part"] == "test" for p in probes), len(new), len(out), SIZE,
                               hashlib.sha256(new).hexdigest()))
    with open(os.path.join(args.out, "gold.json"), "w") as fh:
        json.dump(gold, fh, ensure_ascii=False, sort_keys=True)
    log("gold: %d questions, %.2f answers a question" % (len(gold), sum(map(len, gold.values())) / max(len(gold), 1)))


if __name__ == "__main__":
    main()
