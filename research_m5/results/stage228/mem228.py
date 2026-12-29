"""A look before stage 228: the memory of examples of a kind -- (question, answer) pairs of a school, nothing taught.

re       the school of stage 218 in its own order (the development file of RelationExtraction without the questions
         and the paragraphs of the test of stage 188; seed 218)
nq, hotpot   the first MOST questions of the training file that pass the filter of stage 188 and whose paragraph and
         id are not in the development file, shuffled (seed 228) -- not the order of the school text of stage 199

    python -I -B mem228.py KIND SETS_FOLDER TRAIN_FOLDER OUT.json
"""
import gzip
import json
import os
import random
import sys

M5 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..") + "/"
sys.path.insert(0, M5 + "results/stage188")
import text188 as T  # noqa: E402

kind, sets, train, out = sys.argv[1:5]
MOST = 6000
R = M5 + "results/stage188/data/"
if kind == "re":
    taken = set()
    for name in ("other-probes-1.jsonl", "other-probes-2.jsonl"):
        with open(R + name) as fh:
            taken.update(json.loads(line)["uuid"] for line in fh)
    can, _ = T.questions(os.path.join(sets, "RelationExtraction.jsonl.gz"))
    held = {row[1] for row in can if row[0] in taken}
    tests = b""
    for name in ("other8-1", "other8-2"):
        with open(R + name, "rb") as fh:
            fh.seek(95_000_000)
            tests += fh.read(5_000_000)

    def near(text):
        b = text.encode()
        return b in tests or b[len(b) // 2:][:120] in tests

    free = [row for row in can if row[0] not in taken and row[1] not in held]
    free = [row for row in free if not near(row[1])]
    random.Random(218).shuffle(free)
else:
    name = dict(nq="NaturalQuestionsShort", hotpot="HotpotQA")[kind]
    kept_pages, kept_ids = set(), set()
    can, _ = T.questions(os.path.join(sets, name + ".jsonl.gz"))
    kept_pages.update(row[1] for row in can)
    kept_ids.update(row[0] for row in can)
    free, seen = [], set()
    with gzip.open(os.path.join(train, name + ".jsonl.gz"), "rt", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            if "header" in row:
                continue
            text = T.line(row["context"])
            for q in row["qas"]:
                question = T.line(q["question"])
                listed = [" ".join(a.split()) for a in q["answers"]]
                stands = [T.line(a) for a in listed if a and T.line(a) in text]
                if q["qid"] in seen or not question or not stands:
                    continue
                if T.words(text) + T.words(question) > T.WINDOW:
                    continue
                if text in kept_pages or q["qid"] in kept_ids:
                    continue
                seen.add(q["qid"])
                free.append((q["qid"], text, question, stands[0], listed))
            if len(free) >= MOST:
                break
    random.Random(228).shuffle(free)
with open(out, "w") as fh:
    json.dump([dict(uuid=u, question=q, answer=a) for u, _, q, a, _ in free], fh, ensure_ascii=False)
print(kind, len(free), "examples;", free[0][2], "->", free[0][3])
