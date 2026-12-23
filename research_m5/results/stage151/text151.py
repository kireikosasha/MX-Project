"""Stage 151: the rest of the school of real questions.  The school of stage 145 holds the first 5 MB of pages of the
training set of SQuAD in a fixed random order (text145.py); here the pages that did not go in are put, in the same
order, into more school texts: school8-2, school8-3, ... -- each is the text of stage 145 (enwik8 with the dev and
test halves of the real questions at 90..91 MB) with its bytes 95..100 MB replaced by the next pages.  The order of
the pages is made again by the steps of text145.py, and the first 5 MB are checked to be the school of stage 145
byte for byte.  The pages left at the end that fill less than nine tenths of a text are not used.

    python -I text151.py --train train-v1.1.json --dev dev-v1.1.json --taken ../stage139/data/probes.jsonl \
        --school ../stage145/data/school8 --probes ../stage145/data/school-probes.jsonl --out data
"""
import argparse
import hashlib
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage145"))
import text145 as T  # noqa: E402

MB = T.MB
SIZE = T.TEST[1] - T.TEST[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--taken", required=True, help="probes.jsonl of stage 139: its subjects are left out")
    ap.add_argument("--school", required=True, help="school8 of stage 145")
    ap.add_argument("--probes", required=True, help="school-probes.jsonl of stage 145")
    ap.add_argument("--per", type=int, default=5, help="questions of a paragraph at most (as in stage 145)")
    ap.add_argument("--files", type=int, default=0, help="a trial: so many more school texts at most (0: all the pages)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    with open(args.taken) as fh:
        taken = {json.loads(l)["sub"] for l in fh}
    with open(args.school, "rb") as fh:
        school = fh.read()
    assert len(school) == 100 * MB
    with open(args.probes) as fh:
        rows = [json.loads(l) for l in fh]
    held = {p["sub"] for p in rows if p["split"] == "valid"}  # the subjects of the dev and the test half

    # the same steps as text145.main, so that the pages come in the same order
    rng = random.Random(145)
    pages = T.paragraphs(args.dev, taken, args.per)[0]
    titles = sorted({p[0] for p in pages})
    rng.shuffle(titles)
    first = set(titles[:len(titles) // 2])
    for group in ([p for p in pages if p[0] in first], [p for p in pages if p[0] not in first]):
        rng.shuffle(group)
    pages, articles, left, dropped = T.paragraphs(args.train, taken, args.per)
    rng.shuffle(pages)
    text, ps, used, n = T.region(pages, SIZE, 100000)
    assert text == school[T.TEST[0]:T.TEST[1]], "the first 5 MB of pages are not the school of stage 145"
    assert [p["uuid"] for p in ps] == [p["uuid"] for p in rows if p["split"] == "test"]
    T.log("%s: %d paragraphs with %d questions; the school of stage 145 is the first %d pages (%d questions), made "
          "again byte for byte" % (os.path.basename(args.train), len(pages), sum(p[3] for p in pages), n, len(ps)))

    os.makedirs(args.out, exist_ok=True)
    done, k, total = n, 2, 0
    while done < len(pages) and (not args.files or k < 2 + args.files):
        text, ps, used, n = T.region(pages[done:], SIZE, 100000 + done)
        assert n > 0
        if done + n == len(pages) and used < 0.9 * SIZE:
            # the rest would be a text mostly of empty lines, and every empty line is a point of the pointer
            T.log("the last %d pages (%d questions) fill %d bytes of %d: no text is made of them" % (n, len(ps), used, SIZE))
            break
        for p in ps:
            p.update(split="test", part="taught")
        whole = school[:T.TEST[0]] + text
        assert len(whole) == 100 * MB and whole[:T.TEST[0]] == school[:T.TEST[0]]
        for p in ps:  # the bytes of the answer stand where the record says, and a point is there
            at = T.TEST[0] + p["at"]
            assert whole[at:at + p["length"]] == p["obj"].encode() and whole[at - 1:at] == b" "
        assert not ({p["sub"] for p in ps} & (taken | held))
        with open(os.path.join(args.out, "school8-%d" % k), "wb") as fh:
            fh.write(whole)
        with open(os.path.join(args.out, "school-probes-%d.jsonl" % k), "w") as fh:
            for p in ps:
                fh.write(json.dumps(p, ensure_ascii=False) + "\n")
        words = sorted(len(p["obj"].split()) for p in ps)
        T.log("school8-%d: pages %d..%d of %d (%d pages, %d questions), %d bytes of %d; the answers: %.1f %% of one "
              "word, the middle one of %d words; sha256 %s" % (
                  k, done, done + n, len(pages), n, len(ps), used, SIZE,
                  100.0 * sum(w == 1 for w in words) / len(words), words[len(words) // 2],
                  hashlib.sha256(whole).hexdigest()))
        done, k, total = done + n, k + 1, total + len(ps)
    T.log("more schools: %d texts, %d pages, %d questions; %d pages are left" % (
        k - 2, done - len([p for p in rows if p["split"] == "test" and p["nth"] == 0]), total, len(pages) - done))


if __name__ == "__main__":
    main()
