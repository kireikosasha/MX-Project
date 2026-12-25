"""Stage 159: the page is edited.  If what the device knows is on the page and not in its weights, then changing the
page must change the answer -- with no teaching at all.

Every question stands alone on its page, three times:

  plain   the paragraph as it is, the question, its answer;
  swap    in the paragraph every place where the answer stands is replaced by the answer of another question (of
          another article, of the same kind: with a digit, capitalised, or not; with as many words), and that other
          answer is written after the question;
  made    the same with a string that stands nowhere: every letter of the answer is replaced by a letter (consonants
          and vowels in turn, the case kept), every digit by another digit, everything else is kept.

A question goes in only if all three pages can be made: its answer stands in the paragraph only as whole words, not
in the question and not in the title, has no "&" in it; a swap is found; the pages fit.  The pages go in blocks: all
the plain ones, then all the swapped, then all the made.

edit8  -- enwik8 with its bytes 95..100 MB replaced by such pages for the questions of the test half of the valid
          megabyte of the school (pages the device was never taught on).  edit-probes.jsonl.
known8 -- the same for every ninth question of the taught part of the school text 3 of stage 151 (pages the second
          reader five was taught on, with their answers).  known-probes.jsonl.

    python -I text159.py --train train-v1.1.json --dev dev-v1.1.json --enwik8 enwik8 --taken taken.jsonl \\
        --probes school-probes.jsonl --school-probes school-probes-3.jsonl --out data
"""
import argparse
import hashlib
import json
import os
import random
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage156"))
sys.path.insert(0, os.path.join(HERE, "..", "stage145"))
from text145 import HEAD, MB, TAIL, TEST, escape  # noqa: E402
import search156  # noqa: E402

SIZE = TEST[1] - TEST[0]
CONDS = ("plain", "swap", "made")
CONSONANTS, VOWELS = "bdfgklmnprstvz", "aeiou"
T0 = time.time()


def log(s):
    print("%s (%.0f s)" % (s, time.time() - T0), flush=True)


def whole(s):
    """The pattern of s standing as whole words."""
    return re.compile(r"(?<!\w)" + re.escape(s) + r"(?!\w)")


def kind_of(answer):
    return "digit" if any(c.isdigit() for c in answer) else "capital" if answer[:1].isupper() else "lower"


def words_of(answer):
    return min(len(answer.split()), 4)


def made_of(old, rng):
    """A string of the shape of old that stands nowhere: letters for letters, digits for digits."""
    out, k = [], 0
    for c in old:
        if c.isdigit():
            out.append(rng.choice([d for d in ("123456789" if k == 0 else "0123456789") if d != c]))
            k += 1
        elif c.isalpha():
            new = rng.choice(CONSONANTS if k % 2 == 0 else VOWELS)
            out.append(new.upper() if c.isupper() else new)
            k += 1
        else:
            out.append(c)
            k = 0
    return "".join(out)


def edits_of(rows, library, home, question, rng):
    """For the questions rows: (probe, paragraph, {cond: (text of the paragraph, answer)}) where all three can be
    made; and why the others cannot."""
    pool, lost = {}, {}
    for p in rows:
        pool.setdefault((kind_of(p["obj"]), words_of(p["obj"])), []).append(p)
    out = []
    for p in rows:
        page, q, old = library[home[p["uuid"]]], question[p["uuid"]], p["obj"]
        text, low = page["text"], old.lower()
        pat = whole(old)
        why = ("the answer has an & in it" if "&" in old else
               "the answer is a single byte" if len(old.encode()) < 2 else
               "the answer stands inside a word of the paragraph" if len(pat.findall(text)) != text.count(old) else
               "the answer stands in the question" if old in q else
               "the answer stands in the title" if old in escape(page["title"]) else None)
        if why is None:
            fit = lambda s: (s != old and s.lower() not in low and low not in s.lower() and s not in text
                             and s not in q and s not in escape(page["title"]))
            mine = pool[(kind_of(old), words_of(old))]
            start = rng.randrange(len(mine))
            swap = next((c["obj"] for c in (mine[(start + k) % len(mine)] for k in range(len(mine)))
                         if c["sub"] != p["sub"] and "&" not in c["obj"] and fit(c["obj"])), None)
            made = next((s for s in (made_of(old, rng) for _ in range(20)) if fit(s)), None)
            why = ("no answer of another article to swap in" if swap is None else
                   "no made string" if made is None else None)
        if why is not None:
            lost[why] = lost.get(why, 0) + 1
            continue
        ways = {"plain": (text, old)}
        for cond, new in (("swap", swap), ("made", made)):
            edited = pat.sub(lambda m: new, text)
            assert new in edited and old not in edited
            ways[cond] = (edited, new)
        out.append((p, page, ways))
    return out, lost


def page_of(title, n, text, q, answer):
    head = (HEAD % (escape(title), n, n)).encode() + text.encode() + b"\n\n" + q.encode() + b" "
    return head, head + answer.encode() + TAIL


def write(folder, name, probes_name, e8, edits, question, part):
    """The pages of the first questions whose three pages fit, in blocks by cond."""
    size = lambda e: sum(len(page_of(e[1]["title"], 10 ** 6, text, question[e[0]["uuid"]], a)[1])
                         for text, a in e[2].values())
    total, count = 0, 0
    for e in edits:
        if total + size(e) > SIZE:
            break
        total, count = total + size(e), count + 1
    out, rows, n = bytearray(), [], 1
    for cond in CONDS:
        for p, page, ways in edits[:count]:
            text, answer = ways[cond]
            head, whole_page = page_of(page["title"], n, text, question[p["uuid"]], answer)
            rows.append(dict(uuid=p["uuid"], relation="squad", sub=p["sub"], obj=answer, cond=cond, form="plain",
                             at=len(out) + len(head), length=len(answer.encode()), in_passage=True, in_subject=False,
                             nth=0, split="test", part=part, old=p["obj"], kind=kind_of(p["obj"]),
                             words=len(p["obj"].split()), times=ways["plain"][0].count(p["obj"])))
            out += whole_page
            n += 1
    assert len(out) <= SIZE
    text = e8[:TEST[0]] + bytes(out) + b"\n" * (SIZE - len(out))
    assert len(text) == 100 * MB
    for r in rows:
        assert text[TEST[0] + r["at"]:TEST[0] + r["at"] + r["length"]] == r["obj"].encode()
        assert text[TEST[0] + r["at"] - 1:TEST[0] + r["at"]] == b" "
    with open(os.path.join(folder, name), "wb") as fh:
        fh.write(text)
    with open(os.path.join(folder, probes_name), "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    kinds = {k: sum(e[0]["obj"] is not None and kind_of(e[0]["obj"]) == k for e in edits[:count])
             for k in ("digit", "capital", "lower")}
    log("%s: %d questions of %d that can be edited, three pages each; with a digit %d, capitalised %d, the rest %d; "
        "%d bytes, the pages take %d of %d; sha256 %s; %d answers in %s" % (
            name, count, len(edits), kinds["digit"], kinds["capital"], kinds["lower"], len(text), len(out), SIZE,
            hashlib.sha256(text).hexdigest(), len(rows), probes_name))
    return count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--enwik8", required=True)
    ap.add_argument("--taken", required=True)
    ap.add_argument("--probes", required=True, help="school-probes.jsonl of the school of stage 145")
    ap.add_argument("--school-probes", required=True, help="the probes of a school text whose questions are taught")
    ap.add_argument("--every", type=int, default=9, help="every which taught question goes in")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    valid, train, probes = search156.load(args)
    probes = sorted((p for p in probes if p["part"] == "test"), key=lambda p: p["at"])
    with open(args.school_probes) as fh:
        taught = [p for p in map(json.loads, fh) if p["split"] == "test"]
    taught = sorted(taught, key=lambda p: p["at"])[::args.every]
    with open(args.enwik8, "rb") as fh:
        e8 = fh.read()
    assert len(e8) == 100 * MB
    library = valid + train
    home, question = {}, {}
    for i, page in enumerate(library):
        for uuid, q, a in page["asked"]:
            home[uuid], question[uuid] = i, q
    for p in probes + taught:
        assert library[home[p["uuid"]]]["title"] == p["sub"] and p["obj"] in library[home[p["uuid"]]]["text"]
    os.makedirs(args.out, exist_ok=True)
    rng = random.Random(159)
    for name, probes_name, rows, part, said in (
            ("edit8", "edit-probes.jsonl", probes, "test", "the test half of the valid megabyte"),
            ("known8", "known-probes.jsonl", taught, "taught",
             "every %s of the taught questions of %s" % ("one" if args.every == 1 else "%dth" % args.every,
                                                         os.path.basename(args.school_probes)))):
        edits, lost = edits_of(rows, library, home, question, rng)
        log("%s: %d questions, %d can be edited; the others: %s" % (
            said, len(rows), len(edits), "; ".join("%s %d" % kv for kv in sorted(lost.items())) or "none"))
        write(args.out, name, probes_name, e8, edits, question, part)
    for p, page, ways in edits[:3]:
        log("an example: %r -> swap %r, made %r" % (p["obj"], ways["swap"][1], ways["made"][1]))


if __name__ == "__main__":
    main()
