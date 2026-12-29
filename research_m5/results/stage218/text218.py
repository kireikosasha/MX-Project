"""Stage 218: two more texts for the device with five files of skill.

re8        a school of the fourth skill: the questions of the development file of RelationExtraction (MRQA 2019)
           that the test of stage 188 does not hold -- a question goes in if its id is not in the texts of stage
           188, no question of its paragraph is there, and the PIECE bytes from the middle of its paragraph do not
           stand in those texts (so a school page is never a page of the test, nor a part of one).  They go in as
           in stage 199: each alone under its paragraph, in a random order (a seed), all of them the school (part:
           taught).  re-probes.jsonl says where the answers stand (cond: re).
other8-3   a test of the third skill: the questions of the development file of NewsQA, as stage 188 takes the
           questions of its five sets (an answer of the list stands in the paragraph, the paragraph with the
           question lies inside the window of the device -- 256 words), in a random order, every tenth of them the
           dev part, the others the test part.  other-probes-3.jsonl says where the answers stand (cond: news),
           gold-3.json holds every answer of the list of a question.  The school of NewsQA is the text more8-3 of
           stage 199 (the training file of NewsQA), and the two files of NewsQA share stories: a question is left
           out when its paragraph, or the PIECE bytes from the middle of its paragraph, stand in that school text.

Both are enwik8 with its bytes 95..100 MB replaced by such pages.

    python -I text218.py --sets FOLDER --enwik8 enwik8 --taken other-probes-1.jsonl other-probes-2.jsonl
                         --tests other8-1 other8-2 --school more8-3 --out DIR
"""
import argparse
import hashlib
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.environ.get("MX_RESULTS") or os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(R, "stage188"))
import text188 as T  # noqa: E402  (it puts stage 145 on the path)
from text145 import HEAD, MB, TAIL, TEST, escape  # noqa: E402

SIZE = TEST[1] - TEST[0]
PIECE = 120
log = T.log


def pages_of(rows, e8):
    """rows: (name, cond, part, uuid, paragraph, question, answer).  The text and where the answers stand."""
    out, probes = bytearray(), []
    for name, cond, part, uuid, text, question, answer in rows:
        n = len(probes) + 1
        head = (HEAD % (escape(name), n, n)).encode() + text.encode() + b"\n\n" + question.encode() + b" "
        page = head + answer.encode() + TAIL
        if len(out) + len(page) > SIZE:
            break
        probes.append(dict(uuid=uuid, relation=name, sub=name, obj=answer, cond=cond, form="plain",
                           at=len(out) + len(head), length=len(answer.encode()), in_passage=True,
                           in_subject=False, nth=0, split="test", part=part))
        out += page
    new = e8[:TEST[0]] + bytes(out) + b"\n" * (SIZE - len(out))
    assert len(new) == 100 * MB
    for p in probes:
        assert new[TEST[0] + p["at"]:TEST[0] + p["at"] + p["length"]] == p["obj"].encode()
    return new, probes, len(out)


def keep(folder, text, rows, new, probes):
    with open(os.path.join(folder, text), "wb") as fh:
        fh.write(new)
    with open(os.path.join(folder, rows), "w") as fh:
        for p in probes:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", required=True, help="the folder with NAME.jsonl.gz of the MRQA development sets")
    ap.add_argument("--enwik8", required=True)
    ap.add_argument("--taken", nargs="+", required=True, help="where the answers of the texts of stage 188 stand")
    ap.add_argument("--tests", nargs="+", required=True, help="the texts of stage 188")
    ap.add_argument("--school", required=True, help="more8-3 of stage 199: no paragraph of other8-3 may stand there")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=218)
    args = ap.parse_args()
    with open(args.enwik8, "rb") as fh:
        e8 = fh.read()
    assert len(e8) == 100 * MB
    os.makedirs(args.out, exist_ok=True)
    taken = set()
    for path in args.taken:
        with open(path) as fh:
            taken.update(json.loads(line)["uuid"] for line in fh)

    # the school of RelationExtraction
    name = "RelationExtraction"
    path = os.path.join(args.sets, name + ".jsonl.gz")
    with open(path, "rb") as fh:
        digest = hashlib.sha256(fh.read()).hexdigest()
    can, lost = T.questions(path)
    in_test = sum(row[0] in taken for row in can)
    held = {row[1] for row in can if row[0] in taken}
    tests = b""
    for path in args.tests:
        with open(path, "rb") as fh:
            fh.seek(TEST[0])
            tests += fh.read(SIZE)

    def near(text):
        b = text.encode()
        return b in tests or b[len(b) // 2:][:PIECE] in tests

    free = [row for row in can if row[0] not in taken and row[1] not in held]
    apart = len(free)
    free = [row for row in free if not near(row[1])]
    random.Random(args.seed).shuffle(free)
    new, probes, used = pages_of([(name, "re", "taught", u, t, q, a) for u, t, q, a, _ in free], e8)
    assert not taken & {p["uuid"] for p in probes}
    keep(args.out, "re8", "re-probes.jsonl", new, probes)
    log("re8: %s (re): %d questions can go in (left out: %s), %d of them are in the texts of stage 188, %d more stand "
        "on a paragraph of those and %d more on a paragraph a part of which stands there, and are not taken; %d "
        "questions are taken, each alone on its page, on %d different paragraphs; the pages take %d of %d bytes; "
        "sha256 of the file %s; sha256 of the text %s" % (
            name, len(can), "; ".join("%s %d" % kv for kv in sorted(lost.items())) or "none", in_test,
            len(can) - in_test - apart, apart - len(free), len(probes), len({row[1] for row in free[:len(probes)]}),
            used, SIZE, digest, hashlib.sha256(new).hexdigest()))

    # the test of NewsQA
    name = "NewsQA"
    path = os.path.join(args.sets, name + ".jsonl.gz")
    with open(path, "rb") as fh:
        digest = hashlib.sha256(fh.read()).hexdigest()
    can, lost = T.questions(path)
    assert not taken & {row[0] for row in can}
    with open(args.school, "rb") as fh:
        fh.seek(TEST[0])
        school = fh.read(SIZE)

    def met(text):
        b = text.encode()
        return b in school or b[len(b) // 2:][:PIECE] in school

    fit = len(can)
    shared = {t for t in {row[1] for row in can} if met(t)}
    can = [row for row in can if row[1] not in shared]
    random.Random(args.seed + 1).shuffle(can)
    rows = [(name, "news", "dev" if i % 10 == 0 else "test") + row for i, row in enumerate(can)]
    rows.sort(key=lambda r: r[2] != "dev")  # the dev part first
    gold = {r[3]: r[7] for r in rows}
    assert len(gold) == len(rows)
    new, probes, used = pages_of([r[:7] for r in rows], e8)
    assert len(probes) == len(rows), "the pages of NewsQA do not fit"
    assert not any(met(r[4]) for r in rows)
    keep(args.out, "other8-3", "other-probes-3.jsonl", new, probes)
    with open(os.path.join(args.out, "gold-3.json"), "w") as fh:
        json.dump(gold, fh, ensure_ascii=False, sort_keys=True)
    w = sorted(T.words(r[4]) for r in rows)
    log("other8-3: %s (news): %d questions can go in (left out: %s), %d of them stand on %d paragraphs that the "
        "school text of NewsQA holds too and are not taken; %d questions are taken (dev %d, test %d), on %d different "
        "paragraphs of %d words in the middle; the pages take %d of %d bytes; %.2f answers a question; sha256 of the "
        "file %s; sha256 of the text %s" % (
            name, fit, "; ".join("%s %d" % kv for kv in sorted(lost.items())) or "none", fit - len(rows), len(shared),
            len(rows), sum(p["part"] == "dev" for p in probes), sum(p["part"] == "test" for p in probes),
            len({r[4] for r in rows}), w[len(w) // 2], used, SIZE, sum(map(len, gold.values())) / len(gold), digest,
            hashlib.sha256(new).hexdigest()))
    log("TEXT218 done: %d questions of a school, %d questions of a test" % (
        sum(1 for _ in open(os.path.join(args.out, "re-probes.jsonl"))), len(rows)))


if __name__ == "__main__":
    main()
