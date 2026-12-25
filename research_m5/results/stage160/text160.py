"""Stage 160: a school of holes.  Questions that nobody wrote: a sentence of a paragraph with a piece cut out of it;
the piece is the answer.  The device is to learn what real questions teach it too slowly: which word of the found
sentence begins the answer.

holes8 -- enwik8 with its bytes 95..100 MB replaced by pages of such questions.  The paragraphs are those of the
school text 4 of stage 151 (school-probes-4.jsonl), in its order; each gets up to five questions, each from another
sentence of it.  A question is made so:

  the piece    with a digit (a run of numbers, months, "million", "percent"), capitalised (a run of capitalised
               words, small words like "of" between them allowed), or the rest (one to six words with no
               punctuation between them; the first is a plain word in small letters, not a small one like "of",
               and the last is not a small one; the article before them is taken along half of the time);
               the kind is drawn with the weights 6, 2, 1 among those the sentence has (pieces with a digit are
               rare, and the answers of real questions are of these kinds at about 0.20, 0.33, 0.47);
  the words    up to twelve words of the sentence on each side of the piece, without their punctuation; each is
               dropped with the chance 0.2;
  the form     half of the time a question word stands in the place of the piece ("... submits it to what ...?"),
               half of the time it stands first and the place of the piece is not marked ("What ... submits it
               to ...?"); the question word goes by the kind of the piece (When / In what year / How many / Who /
               What / Which / Where / How / Why).

holes-probes.jsonl says where the answers stand.

    python -I text160.py --train train-v1.1.json --dev dev-v1.1.json --enwik8 enwik8 --taken taken.jsonl \\
        --probes school-probes.jsonl --school-probes school-probes-4.jsonl --out data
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
import text145 as T  # noqa: E402
import search156  # noqa: E402

SIZE = T.TEST[1] - T.TEST[0]
PER = 5
MONTHS = set("January February March April May June July August September October November December".split())
UNITS = {"million", "billion", "thousand", "hundred", "percent", "%"}
JOINS = {"of", "the", "de", "la", "van", "von", "du", "da", "and", "for"}
ARTS = {"the", "a", "an"}
SMALL = set("the of in a an and to was is are were be been being by for on as with that at from it its his her their "
            "this these those has had have not or but than then there he she they we you i who whom whose which what "
            "when where how why did does do so if into about over under after before during between through such "
            "also can could would should may might will shall".split())
EDGE = re.compile(r"^((?:&quot;|&amp;|&lt;|&gt;|[^\w&%])*)(.*?)((?:&quot;|&amp;|&lt;|&gt;|[^\w%])*)$", re.S)
ASK = {"date": ("When", "In what year", "What year", "On what date"), "digit": ("How many", "How much", "What"),
       "capital": ("Who", "What", "Which", "Where"), "lower": ("What", "What", "What", "How", "Why")}
T0 = time.time()


def log(s):
    print("%s (%.0f s)" % (s, time.time() - T0), flush=True)


def tokens_of(sentence):
    """(what stands before the core, the core, what stands after it) for the words of a sentence."""
    return [EDGE.match(t).groups() for t in sentence.split(" ") if t]


def pieces_of(toks, rng):
    """The pieces a sentence offers: {kind: [(i, j)]} -- the words i..j-1."""
    core = [t[1] for t in toks]
    n = len(toks)
    shut = [bool(t[2]) for t in toks]  # punctuation after the word: a piece does not go over it
    open_ = [bool(t[0]) for t in toks]
    digit = [any(c.isdigit() for c in w) for w in core]
    cap = [bool(w) and w[0].isupper() for w in core]
    out = {"digit": [], "capital": [], "lower": []}
    i = 0
    while i < n:
        if digit[i]:
            j = i + 1
            while j < n and not shut[j - 1] and not open_[j] and (digit[j] or core[j] in MONTHS or core[j] in UNITS):
                j += 1
            k = i
            while k > 0 and not shut[k - 1] and not open_[k] and core[k - 1] in MONTHS:
                k -= 1
            out["digit"].append((k, j))
            i = j
        else:
            i += 1
    i = 0
    while i < n:
        if cap[i] and not digit[i]:
            j = i + 1
            while j < n and not shut[j - 1] and not open_[j]:
                if cap[j] and not digit[j]:
                    j += 1
                elif core[j] in JOINS and j + 1 < n and cap[j + 1] and not shut[j] and not open_[j + 1]:
                    j += 2
                else:
                    break
            if not (i == 0 and j == 1):  # the first word of a sentence alone is capitalised anyway
                out["capital"].append((i, j))
            i = j
        else:
            i += 1
    plain = lambda k: bool(core[k]) and core[k].isalpha() and core[k].islower() and core[k] not in SMALL
    starts = [k for k in range(n) if plain(k)]
    for _ in range(4):
        if not starts:
            break
        i = rng.choice(starts)
        j = i + rng.choices((1, 2, 3, 4, 5, 6), (0.15, 0.25, 0.2, 0.15, 0.15, 0.1))[0]
        if j > n or any(shut[k] or open_[k + 1] for k in range(i, j - 1)) or not core[j - 1] \
                or core[j - 1].lower() in SMALL:
            continue
        if i > 0 and core[i - 1].lower() in ARTS and not shut[i - 1] and not open_[i] and rng.random() < 0.5:
            i -= 1
        out["lower"].append((i, j))
        break
    return {k: v for k, v in out.items() if v}


def question_of(toks, i, j, kind, rng):
    core = [t[1] for t in toks]
    span = core[i:j]
    if kind == "digit" and any(w in MONTHS or (w.isdigit() and len(w) == 4 and 1000 <= int(w) <= 2100) for w in span):
        kind = "date"
    ask = rng.choice(ASK[kind])
    left = [w for w in core[max(i - 12, 0):i] if w]
    right = [w for w in core[j:j + 12] if w]
    if left and i - 12 <= 0 and left[0].lower() in SMALL:
        left[0] = left[0].lower()
    keep = lambda ws: [w for w in ws if rng.random() >= 0.2]
    left, right = keep(left), keep(right)
    if len(left) + len(right) < 3:
        return None
    if rng.random() < 0.5:
        words = left + [ask.lower()] + right
        words[0] = words[0][:1].upper() + words[0][1:]
    else:
        words = [ask] + left + right
    return " ".join(words) + "?"


def asked_of(text, rng, per):
    """Up to per (question, answer) of a paragraph, each from another sentence."""
    sents = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9&(])", text)
    rng.shuffle(sents)
    out = []
    for s in sents:
        toks = tokens_of(s)
        if not 8 <= len(toks) <= 70:
            continue
        pieces = pieces_of(toks, rng)
        if not pieces:
            continue
        kinds = sorted(pieces)
        kind = rng.choices(kinds, [{"digit": 6.0, "capital": 2.0, "lower": 1.0}[k] for k in kinds])[0]
        i, j = rng.choice(pieces[kind])
        if j - i > 7:
            continue
        # the answer: from the core of the first word to the core of the last one, as it stands in the sentence
        words = s.split(" ")
        words = [w for w in words if w]
        answer = " ".join(words[i:j])
        answer = answer[len(toks[i][0]):len(answer) - len(toks[j - 1][2])]
        q = question_of(toks, i, j, kind, rng)
        if q is None or not answer or answer not in text or "\n" in answer:
            continue
        out.append((q, answer, kind))
        if len(out) == per:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--enwik8", required=True)
    ap.add_argument("--taken", required=True)
    ap.add_argument("--probes", required=True, help="school-probes.jsonl of the school of stage 145")
    ap.add_argument("--school-probes", required=True, help="the probes of the school text whose paragraphs are used")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    valid, train, _ = search156.load(args)
    with open(args.school_probes) as fh:
        taught = sorted((p for p in map(json.loads, fh) if p["split"] == "test"), key=lambda p: p["at"])
    with open(args.enwik8, "rb") as fh:
        e8 = fh.read()
    assert len(e8) == 100 * T.MB
    library = valid + train
    home = {uuid: i for i, page in enumerate(library) for uuid, _, _ in page["asked"]}
    order = list(dict.fromkeys(home[p["uuid"]] for p in taught))
    rng = random.Random(160)
    pages, kinds, n = [], {"digit": 0, "capital": 0, "lower": 0}, 0
    for i in order:
        asked = asked_of(library[i]["text"], rng, PER)
        if not asked:
            continue
        mine = []
        for q, a, kind in asked:
            mine.append(("hole-%d" % n, q, a))
            n += 1
        pages.append((library[i]["title"], library[i]["text"], mine, len(mine), [k for _, _, k in asked]))
    region, probes, used, count = T.region([p[:4] for p in pages], SIZE, 1)
    flat = [k for p in pages[:count] for k in p[4]]
    assert len(flat) == len(probes)
    for p, kind in zip(probes, flat):
        p.update(split="test", part="taught", kind=kind)
        kinds[kind] += 1
    text = e8[:T.TEST[0]] + region
    assert len(text) == 100 * T.MB
    for r in probes:
        assert text[T.TEST[0] + r["at"]:T.TEST[0] + r["at"] + r["length"]] == r["obj"].encode()
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "holes8"), "wb") as fh:
        fh.write(text)
    with open(os.path.join(args.out, "holes-probes.jsonl"), "w") as fh:
        for r in probes:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    words = [len(p["obj"].split()) for p in probes]
    log("holes8: %d paragraphs of %s (%d of them got questions), %d pages went in with %d questions: with a digit %d, "
        "capitalised %d, the rest %d; answers of one word %d, two %d, three %d, longer %d; %d bytes, the pages take %d "
        "of %d; sha256 %s" % (
            len(order), os.path.basename(args.school_probes), len(pages), count, len(probes), kinds["digit"],
            kinds["capital"], kinds["lower"], sum(w == 1 for w in words), sum(w == 2 for w in words),
            sum(w == 3 for w in words), sum(w > 3 for w in words), len(text), used, SIZE,
            hashlib.sha256(text).hexdigest()))
    for k in (0, 1, 2, 3, 4, 5, 200, 201, 202, 203):
        if k < len(probes):
            p = probes[k]
            q0 = text.rfind(b"\n\n", 0, T.TEST[0] + p["at"]) + 2
            log("an example: %s | %s" % (text[q0:T.TEST[0] + p["at"]].decode("utf-8", "replace").strip(), p["obj"]))


if __name__ == "__main__":
    main()
