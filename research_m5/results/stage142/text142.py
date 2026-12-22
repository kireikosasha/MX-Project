"""Stage 142: a school of reading -- pages that ask facts, for teaching the pointer of stage 141.

The text is laid out as facts8 of stage 139: 10^8 bytes, the first 90 MB are those of enwik8, bytes 90..91 MB (here:
the dev part of the school) and 95..100 MB (the part that is taught) hold pages written here, what is left of each
region is newlines, bytes 91..95 MB are those of enwik8 and are not read.

A page asks one fact of LAMA T-REx in the plain form of stage 139, with the same head and the same templates.  Before
the question stands either the sentence of Wikipedia that states the fact, or the first bytes of the page of the
library whose title is the subject.  The facts are not those of stage 139:

  - no fact that stage 139 took (valid or test), no fact with the subject of one of them, no fact whose sentence is
    the sentence of one of them;
  - only the "seen" relations: of the 35 relations in sorted order, those whose place is not divisible by three (23);
    the other 12 are asked only in the test of stage 139;
  - a subject is taken once in the whole school.

The relations take turns, so that each gives as many pages as it has, up to the size of the region.  Where the bytes
of each answer stand is written to school-probes.jsonl (split "valid": the dev part, "test": the taught part).

    python3 -I text142.py --lama PATH/data.zip --enwik8 PATH/enwik8 --enwik9 PATH/enwik9 --more PATH/more-clean.xml \
        --taken ../stage139/data/probes.jsonl --out data
"""
import argparse
import hashlib
import json
import os
import random
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage139"))
import text139  # noqa: E402
from text139 import MB, TRAIN, VALID, TEST, HEAD, TAIL, escape, log  # noqa: E402


def seen_relations(rels):
    """Of the relations in sorted order, those whose place is not divisible by three."""
    return [r for i, r in enumerate(sorted(rels)) if i % 3 != 0]


def page_of(f, cond, pre, n):
    head = (HEAD % (escape(f["sub"]), n, n)).encode()
    front = (f["sentence"] if cond == "sentence" else f["passage"]) + b"\n\n"
    prompt = escape(pre[f["relation"]].replace("[X]", f["sub"])).encode()
    answer = escape(f["obj"]).encode()
    return head + front + prompt, answer, b"." + TAIL


def region(queues, pre, size, rng, first_id):
    """Pages taken from the queues of the relations in turn until the region is full; the pages are then put in a
    random order.  Returns the bytes, where the answers stand, and how many bytes the pages take."""
    pages, used, n = [], 0, first_id
    while any(queues.values()):
        for rel in sorted(queues):
            if not queues[rel]:
                continue
            f, cond = queues[rel][0]
            before, answer, after = page_of(f, cond, pre, n)
            if used + len(before) + len(answer) + len(after) > size:
                queues[rel] = []  # the region is full for this relation
                continue
            queues[rel].pop(0)
            pages.append((f, cond, before, answer, after))
            used += len(before) + len(answer) + len(after)
            n += 1
    rng.shuffle(pages)
    out, probes = bytearray(), []
    for f, cond, before, answer, after in pages:
        probes.append(dict(uuid=f["uuid"], relation=f["relation"], sub=f["sub"], obj=f["obj"], cond=cond, form="plain",
                           at=len(out) + len(before), length=len(answer),
                           in_passage=(answer in f["passage"]) if cond == "page" else True,
                           in_subject=f["obj"] in f["sub"]))
        out += before + answer + after
    assert len(out) == used <= size
    return bytes(out) + b"\n" * (size - len(out)), probes, used


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lama", required=True, help="data.zip of LAMA")
    ap.add_argument("--enwik8", required=True)
    ap.add_argument("--enwik9", required=True)
    ap.add_argument("--more", required=True, help="the new pages of stage 131, cleaned")
    ap.add_argument("--taken", required=True, help="probes.jsonl of stage 139: its facts are left out")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dev-pages", type=int, default=19, help="facts of each relation asked with the page, dev part")
    ap.add_argument("--dev-sentences", type=int, default=28, help="facts of each relation asked with the sentence, dev part")
    ap.add_argument("--passage", type=int, default=1000, help="bytes of the page of the subject")
    ap.add_argument("--sentence", type=int, default=500, help="the longest sentence taken, bytes")
    ap.add_argument("--library", type=int, default=1000, help="MB of enwik9 read for pages (a quick check reads less)")
    ap.add_argument("--more-limit", type=int, default=0, help="MB of the new pages read for pages (0: all)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = random.Random(142)
    z = zipfile.ZipFile(args.lama)
    rels = text139.relations(z)
    pre = dict(rels)
    seen = seen_relations([r for r, _ in rels])
    with open(args.taken) as fh:
        taken = [json.loads(line) for line in fh]
    taken_ids, taken_subs = {p["uuid"] for p in taken}, {p["sub"] for p in taken}
    facts, taken_sentences = {}, set()
    for rel, _ in rels:
        every = text139.facts_of(z, rel, args.sentence)
        taken_sentences |= {f["sentence"] for f in every if f["uuid"] in taken_ids}
        facts[rel] = every
    assert len(taken_ids) == len({f["uuid"] for v in facts.values() for f in v if f["uuid"] in taken_ids}), \
        "not every fact of stage 139 is found again"
    left = {}
    for rel in seen:
        left[rel] = [f for f in facts[rel] if f["uuid"] not in taken_ids and f["sub"] not in taken_subs
                     and f["sentence"] not in taken_sentences]
        rng.shuffle(left[rel])
    log("LAMA T-REx: %d relations, %d of them seen in the school; stage 139 took %d facts of %d subjects; %d facts are "
        "left for the school" % (len(rels), len(seen), len(taken_ids), len(taken_subs), sum(len(v) for v in left.values())))
    wanted = {escape(f["sub"]).encode() for v in left.values() for f in v}
    found = {}
    text139.find_pages(args.enwik9, 100 * MB, args.library * MB, wanted, found, args.passage)
    text139.find_pages(args.more, 0, args.more_limit * MB if args.more_limit else os.path.getsize(args.more), wanted,
                       found, args.passage)
    log("pages of subjects in all the library: %d of %d subjects" % (len(found), len(wanted)))
    dev, taught, subjects = {}, {}, set()
    for rel in seen:
        with_page, without = [], []
        for f in left[rel]:
            if f["sub"] in subjects:
                continue
            subjects.add(f["sub"])
            p = found.get(escape(f["sub"]).encode())
            (with_page if p is not None else without).append(dict(f, passage=p) if p is not None else f)
        # the facts whose subject has a page are asked with the page, two of five of them and all the others with the sentence
        pages = [f for i, f in enumerate(with_page) if i % 5 < 3]
        sentences = [f for i, f in enumerate(with_page) if i % 5 >= 3] + without
        rng.shuffle(sentences)
        a, b = min(args.dev_pages, len(pages) // 3), min(args.dev_sentences, len(sentences) // 3)  # dev: a third at most
        dev[rel] = [(f, "page") for f in pages[:a]] + [(f, "sentence") for f in sentences[:b]]
        rest = [(f, "page") for f in pages[a:]] + [(f, "sentence") for f in sentences[b:]]
        rng.shuffle(rest)
        taught[rel] = rest
        log("  %s %-45r %4d facts left, %4d with a page: dev %d, to teach up to %d" % (
            rel, pre[rel], len(left[rel]), len(with_page), len(dev[rel]), len(rest)))
    with open(args.enwik8, "rb") as fh:
        e8 = fh.read()
    assert len(e8) == 100 * MB
    parts, probes = {}, []
    for name, (lo, hi), queues in (("valid", VALID, dev), ("test", TEST, taught)):
        parts[name], ps, used = region(queues, pre, hi - lo, rng, 1)
        for p in ps:
            p["split"] = name
        probes += ps
        kinds = {c: sum(p["cond"] == c for p in ps) for c in ("sentence", "page")}
        per = {}
        for p in ps:
            per[p["relation"]] = per.get(p["relation"], 0) + 1
        log("%s: %d pages (%d with the sentence, %d with the page; the page holds the answer for %d), %d bytes of %d; "
            "a relation gives %d..%d pages" % (
                name, len(ps), kinds["sentence"], kinds["page"],
                sum(p["in_passage"] for p in ps if p["cond"] == "page"), used, hi - lo, min(per.values()), max(per.values())))
    text = e8[:TRAIN] + parts["valid"] + e8[VALID[1]:TEST[0]] + parts["test"]
    assert len(text) == 100 * MB and text[:TRAIN] == e8[:TRAIN]
    for p in probes:  # the bytes of the answer stand where the record says
        lo = VALID[0] if p["split"] == "valid" else TEST[0]
        assert text[lo + p["at"]:lo + p["at"] + p["length"]] == escape(p["obj"]).encode()
    assert not ({p["uuid"] for p in probes} & taken_ids) and not ({p["sub"] for p in probes} & taken_subs)
    assert len({p["sub"] for p in probes}) == len(probes), "a subject is asked twice"
    with open(os.path.join(args.out, "school8"), "wb") as fh:
        fh.write(text)
    with open(os.path.join(args.out, "school-probes.jsonl"), "w") as fh:
        for p in probes:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    log("school8: %d bytes, sha256 %s; %d answers in school-probes.jsonl" % (
        len(text), hashlib.sha256(text).hexdigest(), len(probes)))


if __name__ == "__main__":
    main()
