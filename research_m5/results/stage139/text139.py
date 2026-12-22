"""Stage 139: questions about facts, written as pages of a text laid out like enwik8.

The text is 10^8 bytes.  Its first 90 MB are those of enwik8, so the memory of the corpus is that of enwik8 and the
kept cells read it as they are.  Bytes 90..91 MB (valid) and 95..100 MB (test) hold pages written here; what is left of
each region is filled with newlines; bytes 91..95 MB are those of enwik8 and are not read.

A page asks one fact of LAMA T-REx (Petroni et al., 2019: a subject, a relation with a sentence template, an object
of one word).  Only the relations whose template ends with the object are taken, so that a reader that goes from left
to right has the whole question before the answer.  The page has the subject as its title and its text ends with the
template: "Allan Peiper was born in Alexandra." (the plain form) or "Allan Peiper was born in [[Alexandra]]." (the
link form: this is how Wikipedia writes a name it mentions).  Before the template stands

  closed    nothing: the cell has its weights, the memory of enwik8 and its library;
  sentence  one sentence of Wikipedia that states the fact (the evidence T-REx gives, the answer put back; plain form);
  page      the first bytes of the page of the library whose title is the subject (redirects are not taken).

A fact is taken if its subject has such a page and it has such a sentence.  The five kinds of pages (closed plain,
closed link, sentence plain, page plain, page link) stand in five blocks, the facts in a new random order in each, so
the pages of one fact are far apart and the neighbours of a page ask other relations.  Where the bytes of each answer
stand is written to probes.jsonl.

    python3 -I text139.py --lama PATH/data.zip --enwik8 PATH/enwik8 --enwik9 PATH/enwik9 --more PATH/more-clean.xml \
        --out data
"""
import argparse
import hashlib
import json
import mmap
import os
import random
import re
import time
import zipfile

MB = 10 ** 6
TRAIN, VALID, TEST = 90 * MB, (90 * MB, 91 * MB), (95 * MB, 100 * MB)
TITLE = re.compile(rb"\n    <title>([^\n]*)</title>\n")
OPEN = b'<text xml:space="preserve">'
HEAD = ('  <page>\n    <title>%s</title>\n    <id>%d</id>\n    <revision>\n      <id>%d</id>\n'
        '      <timestamp>2006-03-03T00:00:00Z</timestamp>\n      <contributor>\n        <username>Probe</username>\n'
        '        <id>1</id>\n      </contributor>\n      <text xml:space="preserve">')
TAIL = b'</text>\n    </revision>\n  </page>\n'
BLOCKS = (("closed", "plain"), ("closed", "link"), ("sentence", "plain"), ("page", "plain"), ("page", "link"))
T0 = time.time()


def log(s):
    print("%s (%.0f s)" % (s, time.time() - T0), flush=True)


def escape(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def relations(z):
    """The relations of T-REx whose template ends with the object: (name, the template up to the object)."""
    names, out = set(z.namelist()), []
    for line in z.read("data/relations.jsonl").decode().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        t = r["template"]
        if t.endswith("[Y] .") and t.count("[X]") == 1 and t.count("[Y]") == 1 and \
                "data/TREx/%s.jsonl" % r["relation"] in names:
            out.append((r["relation"], t[:-len("[Y] .")]))
    return sorted(out)


def facts_of(z, rel, longest):
    """The facts of a relation, each subject and object once, with the first sentence that fits."""
    seen, out = set(), []
    with z.open("data/TREx/%s.jsonl" % rel) as fh:
        for line in fh:
            d = json.loads(line)
            key = (d["sub_label"], d["obj_label"])
            if key in seen or not d["sub_label"].strip() or not d["obj_label"].strip():
                continue
            seen.add(key)
            sentence = None
            for e in d["evidences"]:
                s = e["masked_sentence"]
                if s.count("[MASK]") != 1 or "\n" in s:
                    continue
                s = escape(s.replace("[MASK]", d["obj_label"]).strip()).encode()
                if 30 <= len(s) <= longest:
                    sentence = s
                    break
            if sentence is not None:
                out.append(dict(uuid=d["uuid"], relation=rel, sub=d["sub_label"], obj=d["obj_label"], sentence=sentence))
    return out


def cut(body, n):
    """The first n bytes of the text of a page, ended at a line, a sentence or a word."""
    if len(body) <= n:
        return body.rstrip()
    p = body[:n]
    at = p.rfind(b"\n")
    if at < 0.6 * n:
        at = p.rfind(b". ") + 1
    if at < 0.6 * n:
        at = p.rfind(b" ")
    return p[:at].rstrip() if at > 0 else b""


def find_pages(path, start, end, wanted, found, n):
    """The starts of the pages whose titles are wanted (the first page of each title; not a redirect, not a stub)."""
    with open(path, "rb") as fh:
        mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        end = min(end, len(mm))
        for m in TITLE.finditer(mm, start, end):
            title = m.group(1)
            if title not in wanted or title in found:
                continue
            a = mm.find(OPEN, m.end(), min(end, m.end() + 4000))
            if a < 0 or mm.find(b"</page>", m.end(), a) >= 0:
                continue
            raw = mm[a + len(OPEN):min(end, a + len(OPEN) + n + 600)]
            e = raw.find(b"</text>")
            body = raw if e < 0 else raw[:e]
            if body[:9].upper() == b"#REDIRECT" or len(body) < 200:
                continue
            p = cut(body, n)
            try:
                p.decode("utf-8")
            except UnicodeDecodeError:
                continue
            if len(p) >= 200:
                found[title] = p
        mm.close()


def region(facts, pre, size, rng, first_id):
    """The pages of a region (five blocks) filled up to its size with newlines, and where the answers stand."""
    out, probes, n = bytearray(), [], first_id
    for cond, form in BLOCKS:
        order = list(facts)
        rng.shuffle(order)
        for f in order:
            head = (HEAD % (escape(f["sub"]), n, n)).encode()
            n += 1
            front = b"" if cond == "closed" else (f["sentence"] if cond == "sentence" else f["passage"]) + b"\n\n"
            prompt = escape(pre[f["relation"]].replace("[X]", f["sub"])).encode() + (b"[[" if form == "link" else b"")
            answer = escape(f["obj"]).encode()
            at = len(out) + len(head) + len(front) + len(prompt)
            out += head + front + prompt + answer + (b"]]." if form == "link" else b".") + TAIL
            probes.append(dict(uuid=f["uuid"], relation=f["relation"], sub=f["sub"], obj=f["obj"], cond=cond, form=form,
                               at=at, length=len(answer), in_passage=answer in f["passage"],
                               in_subject=f["obj"] in f["sub"]))
    assert len(out) <= size, "the pages take %d bytes of %d" % (len(out), size)
    return bytes(out) + b"\n" * (size - len(out)), probes, len(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lama", required=True, help="data.zip of LAMA")
    ap.add_argument("--enwik8", required=True)
    ap.add_argument("--enwik9", required=True)
    ap.add_argument("--more", required=True, help="the new pages of stage 131, cleaned")
    ap.add_argument("--out", required=True)
    ap.add_argument("--valid-per", type=int, default=6, help="facts of each relation in valid")
    ap.add_argument("--test-per", type=int, default=30, help="facts of each relation in the test")
    ap.add_argument("--passage", type=int, default=1000, help="bytes of the page of the subject")
    ap.add_argument("--sentence", type=int, default=500, help="the longest sentence taken, bytes")
    ap.add_argument("--library", type=int, default=1000, help="MB of enwik9 read for pages (a quick check reads less)")
    ap.add_argument("--more-limit", type=int, default=0, help="MB of the new pages read for pages (0: all)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = random.Random(139)
    z = zipfile.ZipFile(args.lama)
    rels = relations(z)
    pre = dict(rels)
    facts = {}
    for rel, _ in rels:
        facts[rel] = facts_of(z, rel, args.sentence)
        rng.shuffle(facts[rel])
    log("LAMA T-REx: %d relations whose template ends with the object, %d facts with a sentence" % (
        len(rels), sum(len(v) for v in facts.values())))
    wanted = {escape(f["sub"]).encode() for v in facts.values() for f in v}
    found = {}
    find_pages(args.enwik9, 100 * MB, args.library * MB, wanted, found, args.passage)
    log("pages of subjects in enwik9 beyond its first 100 MB: %d of %d subjects" % (len(found), len(wanted)))
    find_pages(args.more, 0, args.more_limit * MB if args.more_limit else os.path.getsize(args.more), wanted, found,
               args.passage)
    log("pages of subjects in all the library: %d of %d subjects" % (len(found), len(wanted)))
    chosen = {"valid": [], "test": []}
    for rel, _ in rels:
        usable = []
        for f in facts[rel]:
            p = found.get(escape(f["sub"]).encode())
            if p is not None:
                usable.append(dict(f, passage=p))
        chosen["valid"] += usable[:args.valid_per]
        chosen["test"] += usable[args.valid_per:args.valid_per + args.test_per]
        log("  %s %-45r %4d facts, %4d with a page: valid %d, test %d" % (
            rel, pre[rel], len(facts[rel]), len(usable), len(usable[:args.valid_per]),
            len(usable[args.valid_per:args.valid_per + args.test_per])))
    with open(args.enwik8, "rb") as fh:
        e8 = fh.read()
    assert len(e8) == 100 * MB
    parts, probes = {}, []
    for name, (lo, hi) in (("valid", VALID), ("test", TEST)):
        parts[name], ps, used = region(chosen[name], pre, hi - lo, rng, 1)
        for p in ps:
            p["split"] = name
        probes += ps
        with_answer = sum(p["in_passage"] for p in ps if p["cond"] == "page" and p["form"] == "plain")
        log("%s: %d facts, %d pages, %d bytes of %d; the page of the subject holds the answer for %d facts" % (
            name, len(chosen[name]), len(ps), used, hi - lo, with_answer, ))
    text = e8[:TRAIN] + parts["valid"] + e8[VALID[1]:TEST[0]] + parts["test"]
    assert len(text) == 100 * MB and text[:TRAIN] == e8[:TRAIN]
    for p in probes:  # the bytes of the answer stand where the record says
        lo = VALID[0] if p["split"] == "valid" else TEST[0]
        assert text[lo + p["at"]:lo + p["at"] + p["length"]] == escape(p["obj"]).encode()
    with open(os.path.join(args.out, "facts8"), "wb") as fh:
        fh.write(text)
    with open(os.path.join(args.out, "probes.jsonl"), "w") as fh:
        for p in probes:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    log("facts8: %d bytes, sha256 %s; %d answers in probes.jsonl; LAMA data.zip sha256 %s" % (
        len(text), hashlib.sha256(text).hexdigest(), len(probes),
        hashlib.sha256(open(args.lama, "rb").read()).hexdigest()))


if __name__ == "__main__":
    main()
