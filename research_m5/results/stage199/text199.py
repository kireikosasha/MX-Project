"""Stage 199: a school of several sets.  The device was taught on the questions of SQuAD only, and it reads the
questions of other people by half (stage 188).  Here questions of the training files of three other sets of MRQA
2019 are put into texts the cell can read, so the reader can go to school on them:

    NaturalQuestionsShort   paragraphs of Wikipedia, queries people typed into a search engine
    HotpotQA                two paragraphs of Wikipedia, questions that need both
    NewsQA                  news stories of CNN, questions people wrote from the headline

A question goes in as it does in stage 188 (text188.questions: an answer of its list stands in the paragraph, and
the paragraph with the question lies inside the window of the device -- 256 words), and stands alone under its
paragraph in the same layout.  Left out, so that the test of stage 188 stays a test: every paragraph that stands in
a development file of the five sets of stage 188 (--dev), with all its questions, and every question whose id is
there.  The questions of a set are taken in a random order (a seed a set) while they fit into the 5 MB of pages of
one text; all of them are the school (part: taught).

more8-1 (NaturalQuestionsShort), more8-2 (HotpotQA), more8-3 (NewsQA) -- enwik8 with its bytes 95..100 MB replaced
by such pages; more-probes-N.jsonl say where the answers stand (cond: the set).

    python -I text199.py --train FOLDER --dev FOLDER --enwik8 enwik8 --out DIR
"""
import argparse
import hashlib
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage188"))
import text188 as T  # noqa: E402  (it puts stage 145 on the path)
from text145 import HEAD, MB, TAIL, TEST, escape  # noqa: E402

SIZE = TEST[1] - TEST[0]
SETS = (("NaturalQuestionsShort", "nq"), ("HotpotQA", "hotpot"), ("NewsQA", "news"))
log = T.log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True, help="the folder with NAME.jsonl.gz of the MRQA training sets")
    ap.add_argument("--dev", required=True, help="the folder with the development sets stage 188 reads")
    ap.add_argument("--enwik8", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=199)
    args = ap.parse_args()
    with open(args.enwik8, "rb") as fh:
        e8 = fh.read()
    assert len(e8) == 100 * MB
    os.makedirs(args.out, exist_ok=True)
    # what the test of stage 188 can hold: every paragraph and every id of its five development files
    kept_pages, kept_ids = set(), set()
    for name, _ in T.SETS:
        can, _ = T.questions(os.path.join(args.dev, name + ".jsonl.gz"))
        kept_pages.update(row[1] for row in can)
        kept_ids.update(row[0] for row in can)
    log("the test of stage 188 stays a test: %d paragraphs and %d questions of its five development files are not "
        "taken into the school" % (len(kept_pages), len(kept_ids)))
    seen = set()
    for k, (name, short) in enumerate(SETS):
        path = os.path.join(args.train, name + ".jsonl.gz")
        with open(path, "rb") as fh:
            digest = hashlib.sha256(fh.read()).hexdigest()
        can, lost = T.questions(path)
        free = [row for row in can if row[1] not in kept_pages and row[0] not in kept_ids and row[0] not in seen]
        random.Random(args.seed + k).shuffle(free)
        out, probes = bytearray(), []
        for uuid, text, question, answer, _ in free:
            n = len(probes) + 1
            head = (HEAD % (escape(name), n, n)).encode() + text.encode() + b"\n\n" + question.encode() + b" "
            page = head + answer.encode() + TAIL
            if len(out) + len(page) > SIZE:
                break
            probes.append(dict(uuid=uuid, relation=name, sub=name, obj=answer, cond=short, form="plain",
                               at=len(out) + len(head), length=len(answer.encode()), in_passage=True,
                               in_subject=False, nth=0, split="test", part="taught"))
            seen.add(uuid)
            out += page
        new = e8[:TEST[0]] + bytes(out) + b"\n" * (SIZE - len(out))
        assert len(new) == 100 * MB
        for p in probes:
            assert new[TEST[0] + p["at"]:TEST[0] + p["at"] + p["length"]] == p["obj"].encode()
        with open(os.path.join(args.out, "more8-%d" % (k + 1)), "wb") as fh:
            fh.write(new)
        with open(os.path.join(args.out, "more-probes-%d.jsonl" % (k + 1)), "w") as fh:
            for p in probes:
                fh.write(json.dumps(p, ensure_ascii=False) + "\n")
        pages = len({row[1] for row in free[:len(probes)]})
        log("more8-%d: %s (%s): %d questions can go in (left out: %s), %d of them stand on a paragraph or under an "
            "id of the test of stage 188 and are not taken; %d questions are taken, each alone on its page, on %d "
            "different paragraphs; the pages take %d of %d bytes; sha256 of the file %s; sha256 of the text %s" % (
                k + 1, name, short, len(can), "; ".join("%s %d" % kv for kv in sorted(lost.items())) or "none",
                len(can) - len(free), len(probes), pages, len(out), SIZE, digest, hashlib.sha256(new).hexdigest()))
    log("TEXT199 done: %d questions of %d sets are the school" % (len(seen), len(SETS)))


if __name__ == "__main__":
    main()
