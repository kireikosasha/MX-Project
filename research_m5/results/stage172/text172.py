"""Stage 172: a school for a judge in the layout of the deed.  The judge of stage 158 (found) was taught where a page
holds up to five questions in the order of the school, on another first reading than the device now reads with, and
its pages were searched among all the paragraphs of SQuAD -- the paragraphs of the real questions too.  Here a
question of a school stands the way a question stands in the deed: alone under a paragraph a search found for it.

deed8-N -- enwik8 with its bytes 95..100 MB replaced by pages on which a question of the taught part of a school
text stands alone under the paragraph the search (search156.py, unchanged: BM25 over words, no weights, the words of
the title count) puts first, second or third for it: the paragraph, the question, the answer.  The search goes over
the paragraphs of the training set of SQuAD only, so no paragraph of a real question is ever on a page of this
school.  The questions of a school text are taken every third one (then the next third, then the last) until the
5 MB are full; with several ranks they take turns.  deed-probes-N.jsonl says where the answers stand (cond: deed;
rank; found: the paragraph is the one of the question; inside: the answer stands in the paragraph as it is written;
was: the place the question had on its page of the school).

--sole DIR: the probes of sole8 of stage 168 -- writes sole-dev-probes.jsonl, its dev half marked the way a teaching
takes the answers it chooses an epoch by.

    python -I text172.py --train train-v1.1.json --dev dev-v1.1.json --enwik8 enwik8 --taken taken.jsonl \\
        --probes school-probes.jsonl --text 1 school-probes-3.jsonl 1 --text 2 school-probes-4.jsonl 1 \\
        --text 3 school-probes-5.jsonl 2,3 --sole DIR --out DIR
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
T0 = time.time()


def log(s):
    print("%s (%.0f s)" % (s, time.time() - T0), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--enwik8", required=True)
    ap.add_argument("--taken", required=True)
    ap.add_argument("--probes", required=True, help="school-probes.jsonl of the school of stage 145")
    ap.add_argument("--text", nargs=3, action="append", required=True, metavar=("N", "SCHOOL-PROBES", "RANKS"),
                    help="deed8-N: the questions of the taught part of a school text, the ranks of the page (1 or 2,3)")
    ap.add_argument("--sole", help="the folder with sole-probes.jsonl of stage 168")
    ap.add_argument("--limit", type=int, default=0, help="a trial: so many questions of a school text only")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    valid, train, real = search156.load(args)
    with open(args.enwik8, "rb") as fh:
        e8 = fh.read()
    assert len(e8) == 100 * MB
    library = train  # the paragraphs of the real questions (valid) are not searched and stand on no page
    assert all(p["source"] == "train" for p in library)
    index = search156.Index(library, True)
    home, question = {}, {}
    for i, page in enumerate(library):
        for uuid, q, _ in page["asked"]:
            home[uuid], question[uuid] = i, q
    assert not any(p["uuid"] in home for p in real), "a real question is in the library of the school"
    log("the library of the school: %d paragraphs of the training set of SQuAD (%d more of the real questions are "
        "left out), %d questions" % (len(library), len(valid), len(home)))
    os.makedirs(args.out, exist_ok=True)
    for name, path, ranks in args.text:
        ranks = [int(k) for k in ranks.split(",")]
        assert ranks and all(k >= 1 for k in ranks)
        with open(path) as fh:
            taught = sorted((p for p in map(json.loads, fh) if p["split"] == "test"), key=lambda p: p["at"])
        for p in taught:
            assert library[home[p["uuid"]]]["title"] == p["sub"] and p["obj"] in library[home[p["uuid"]]]["text"]
        if args.limit:
            taught = taught[:args.limit]
        order = taught[0::3] + taught[1::3] + taught[2::3]
        out, rows, n = bytearray(), [], 1
        for p in order:
            u, rank = p["uuid"], ranks[len(rows) % len(ranks)]
            s = index.scores(question[u])
            top = np.lexsort((np.arange(index.n), -s))[:max(ranks)]  # search156.Index.find: the best first, ties: the earlier
            i = int(top[rank - 1])
            found = library[i]
            head = (HEAD % (escape(found["title"]), n, n)).encode() + found["text"].encode() + b"\n\n" + \
                question[u].encode() + b" "
            page = head + p["obj"].encode() + TAIL
            if len(out) + len(page) > SIZE:
                break
            rows.append(dict(uuid=u, relation="squad", sub=p["sub"], obj=p["obj"], cond="deed", form="plain",
                             at=len(out) + len(head), length=p["length"], in_passage=True, in_subject=False, nth=0,
                             was=p["nth"], split="test", part="taught", rank=rank, found=bool(i == home[u]),
                             inside=bool(p["obj"] in found["text"]), score=round(float(s[i]), 4),
                             first=round(float(s[int(top[0])]), 4)))
            out += page
            n += 1
        text = e8[:TEST[0]] + bytes(out) + b"\n" * (SIZE - len(out))
        assert len(text) == 100 * MB
        for r in rows:
            assert text[TEST[0] + r["at"]:TEST[0] + r["at"] + r["length"]] == r["obj"].encode()
            assert text[TEST[0] + r["at"] - 1:TEST[0] + r["at"]] == b" "
        assert len({r["uuid"] for r in rows}) == len(rows)
        with open(os.path.join(args.out, "deed8-%s" % name), "wb") as fh:
            fh.write(text)
        with open(os.path.join(args.out, "deed-probes-%s.jsonl" % name), "w") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        share = lambda key, k: 100.0 * sum(r[key] for r in rows if r["rank"] == k) / max(sum(r["rank"] == k for r in rows), 1)
        log("deed8-%s: %d questions of %s (of %d), each alone on the page a search found %s for it; the paragraph is "
            "the one of the question for %s %%, the answer stands in it for %s %%; %d bytes, the pages take %d of %d; "
            "sha256 %s" % (
                name, len(rows), os.path.basename(path), len(taught), " or ".join("number %d" % k for k in ranks),
                " / ".join("%.1f" % share("found", k) for k in ranks),
                " / ".join("%.1f" % share("inside", k) for k in ranks), len(text), len(out), SIZE,
                hashlib.sha256(text).hexdigest()))
    if args.sole:
        with open(os.path.join(args.sole, "sole-probes.jsonl")) as fh:
            dev = [p for p in map(json.loads, fh) if p["part"] == "dev"]
        for p in dev:
            p.update(split="valid", in_passage=True)
        with open(os.path.join(args.out, "sole-dev-probes.jsonl"), "w") as fh:
            for p in dev:
                fh.write(json.dumps(p, ensure_ascii=False) + "\n")
        log("sole-dev-probes.jsonl: %d answers of the dev half of sole8, to choose an epoch by" % len(dev))


if __name__ == "__main__":
    main()
