"""After stage 158, a look (not a rule): where does the ready device (the cell, whole-6, five) lose an answer when
the page is given?  It reads the kept states and log-probabilities of find8 of stage 156 (the way "given").

  words    is the answer lost at its first word, at the decision to go on, or at a later word;
  misses   when the first choice is not the first word of the answer: how far it is from it, in the same sentence or
           not, inside the answer, which place the right word takes;
  greedy   an estimate of what the device would write if it always took its first choice: the first choice is the
           first word of the answer (and has more weight than "none of them") and every byte after that word gets
           more than a half;
  laws     (--laws, the dev half only) probes of counted laws laid over the weights of the candidates, with no
           teaching: the kind of the first word of an answer after questions that begin so (counted over the
           questions of the training set of SQuAD), the place of an answer among the words of the question on the
           page, and, for comparison, a plain sharpening of the weights.

    python where158.py --part dev --squad DIR --laws
    python where158.py --part test
"""
import argparse
import collections
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
for stage in ("stage156", "stage148", "stage146", "stage145", "stage144", "stage141"):
    sys.path.insert(0, os.path.join(HERE, "..", stage))
import point146  # noqa: E402
import point148  # noqa: E402
import states144  # noqa: E402

POINTERS = os.path.join(HERE, "..", "..", "colab", "pointers")
ISW = point146.IS_WORD
HALF = np.log(0.5)
ARTS = {"the", "a", "an"}
PREPS = set("of in on at to by for from with as into during since until after before about between through over under "
            "and or".split())
STOP = set("the of in a an and to was is are were what who whom whose when where which how why did does do by for on as "
           "with that at from it be his her their its this these those has had have not or but than then there he she "
           "they we you i one s t many much most more some any all also been being can could would should may might "
           "will shall into about over under after before during between through such other same new first".split())


def words_with(text):
    """(the word before, the gap, the word, where it begins in bytes) for every word of a text."""
    b = text.encode()
    out, i, prev, pend, n = [], 0, "", 0, len(text.encode())
    while i < n:
        if ISW[b[i]]:
            j = i
            while j < n and ISW[b[j]]:
                j += 1
            out.append((prev, b[pend:i].decode("utf-8", "replace"), b[i:j].decode("utf-8", "replace"), i))
            prev, pend, i = out[-1][2], j, j
        else:
            i += 1
    return out


def look_of(w, common):
    if not w:
        return "none"
    if w.isdigit():
        return "D4" if len(w) == 4 else "D"
    if any(c.isdigit() for c in w):
        return "Dx"
    if w.isupper() and len(w) > 1:
        return "CAPS"
    if w[0].isupper():
        return "Cap"
    return "w:" + w if w in common else "low"


def before_of(prev, gap):
    if prev == "" or "." in gap or "\n" in gap:
        return "sent"
    if gap != " ":
        return "quote" if ("quot" in gap or "'" in gap) else "paren" if "(" in gap else "comma" if "," in gap else "gap"
    low = prev.lower()
    if low in ARTS:
        return "art"
    if low in PREPS:
        return "prep"
    if any(c.isdigit() for c in prev):
        return "D"
    return "Cap" if prev[0].isupper() else "low"


def keys_of(q, n):
    ws = q.lower().replace("?", " ").split()
    return [" ".join(ws[:k]) for k in range(n, 0, -1)]


def content(q):
    return {w[2].lower() for w in words_with(q)} - STOP


def bucket(d):
    return 0 if d is None else 1 if d == 1 else 2 if d == 2 else 3 if d <= 4 else 4 if d <= 8 else 5 if d <= 16 else 6


def cells_of(seq, qw):
    """For the words of a page in their order: (the word is of the question, how far the nearest word of the question
    is on the left, on the right)."""
    hit = [w.lower() in qw for w in seq]
    n = len(seq)
    left, right, last = [None] * n, [None] * n, None
    for i in range(n):
        left[i] = None if last is None else i - last
        last = i if hit[i] else last
    last = None
    for i in range(n - 1, -1, -1):
        right[i] = None if last is None else last - i
        last = i if hit[i] else last
    return [(hit[i], bucket(left[i]), bucket(right[i])) for i in range(n)]


def rows_of(args, probes, text):
    """For every answer that begins with a word: the weights after both readings, the candidates."""
    counts = point146.counts_of(args.counts)
    points = states144.load(os.path.join(args.find, "states", "find"))
    words = point146.Words(points, counts)
    head = point146.head_of(os.path.join(POINTERS, "whole-6.pt"))[0]
    reader, kept = point148.again_of(os.path.join(POINTERS, "five.pt"))
    where = {int(a): i for i, a in enumerate(points.at)}
    made = point146.keys_of(head, points)
    order = sorted(range(len(probes)), key=lambda i: probes[i]["at"])
    rows = []
    word = lambda a, r: text[int(a):int(a) + int(r)].decode("utf-8", "replace")
    with torch.no_grad():
        for s in range(0, len(order), 64):
            some = order[s:s + 64]
            pts = np.array([where[probes[i]["at"]] for i in some])
            _, logw2, lead, clen, _ = point148.both_readings(head, reader, points, words, pts, made, kept["tau"])
            lo, hi, cand, there, _, _ = points.candidates(pts)
            right = there & (lead >= clen) & (clen == points.run[pts][:, None])
            for b, i in enumerate(some):
                ci = np.minimum(cand[b] + lo, len(points.words) - 1)
                wp, pp = points.words[ci], points.words[np.maximum(ci - 1, 0)]
                at, run, pat, prun = points.at[wp], points.run[wp], points.at[pp], points.run[pp]
                here = int(points.at[pts[b]])
                q0 = text.rfind(b"\n\n", 0, here) + 2
                rows.append(dict(
                    p=probes[i], two=np.asarray(logw2[b], dtype=np.float64), there=there[b].copy(),
                    right=right[b].copy(), at=at.astype(np.int64), here=here,
                    q=text[q0:here].decode("utf-8", "replace"),
                    words=[word(a, r) if t else "" for a, r, t in zip(at, run, there[b])],
                    prevs=[word(a, r) if t else "" for a, r, t in zip(pat, prun, there[b])],
                    gap=[text[int(a) + int(r):int(c)].decode("utf-8", "replace") if t else ""
                         for a, r, c, t in zip(pat, prun, at, there[b])]))
    return rows


def say_words(probes, ll, part):
    first, whole, lens, goes, word = [], [], [], {}, {}
    for p in probes:
        obj = p["obj"].encode()
        got = np.asarray(ll[p["at"]:p["at"] + p["length"]], dtype=np.float64) > HALF
        whole.append(bool(got.all()))
        cuts = [-1] + [i for i, c in enumerate(obj) if c == 32] + [len(obj)]
        spans = [(cuts[k] + 1, cuts[k + 1]) for k in range(len(cuts) - 1)]
        lens.append(len(spans))
        ok = bool(got[spans[0][0]:spans[0][1]].all())
        first.append(ok)
        for k in range(1, len(spans)):
            if not ok:
                break
            a, b = spans[k]
            goes.setdefault(min(k, 4), []).append(bool(got[a - 1]))
            if not got[a - 1]:
                break
            ok = bool(got[a:b].all())
            word.setdefault(min(k, 4), []).append(ok)
    first, whole, lens = np.array(first), np.array(whole), np.array(lens)
    print("words (the %s half, the page given, %d answers): written %.1f %%; the first word is written at %.1f %%" % (
        part, len(probes), 100 * whole.mean(), 100 * first.mean()))
    for label, m in (("of 1 word", lens == 1), ("of 2 words", lens == 2), ("of 3 words", lens == 3),
                     ("longer", lens > 3)):
        print("    answers %-10s (%4d): the first word %.1f %%, the whole answer %.1f %%" % (
            label, m.sum(), 100 * first[m].mean(), 100 * whole[m].mean()))
    for k in sorted(goes):
        print("    word %s%d, when all before it is written: the space before it gets more than a half at %.1f %% of "
              "%d; then the word is written at %.1f %% of %d" % (
                  "" if k < 4 else "from ", k + 1, 100 * np.mean(goes[k]), len(goes[k]), 100 * np.mean(word[k]),
                  len(word[k])))


def say_misses(rows, text, part):
    n = len(rows)
    hit = [r for r in rows if r["right"].any() and r["right"][int(np.where(r["there"], r["two"][1:], -np.inf).argmax())]]
    none = [r for r in rows if not r["right"].any()]
    miss = [r for r in rows if r["right"].any() and not r["right"][int(np.where(r["there"], r["two"][1:], -np.inf).argmax())]]
    print("misses (the %s half, %d answers that begin with a word): the first choice is the first word of the answer "
          "at %.1f %%; the word is not among the candidates at %.1f %%; a miss at %.1f %%" % (
              part, n, 100 * len(hit) / n, 100 * len(none) / n, 100 * len(miss) / n))
    near, same, inside, rank = [], [], [], []
    for r in miss:
        w = np.where(r["there"], r["two"][1:], -np.inf)
        top, good = int(w.argmax()), np.flatnonzero(r["right"])
        g = int(good[np.abs(good - top).argmin()])
        near.append(int(np.abs(good - top).min()))
        a, b = sorted((int(r["at"][top]), int(r["at"][g])))
        same.append(b". " not in text[a:b] and b"\n" not in text[a:b])
        inside.append(0 < int(r["at"][top]) - int(r["at"][g]) < len(r["p"]["obj"].encode()))
        rank.append(int((w > w[good].max()).sum()) + 1)
    near, same, inside, rank = map(np.array, (near, same, inside, rank))
    print("    of the %d misses: the chosen word is a later word of the answer at %.1f %%; it is 1 word from the right "
          "one at %.1f %%, 2 at %.1f %%, 3-5 at %.1f %%, 6-15 at %.1f %%, further at %.1f %%; no end of a sentence "
          "between them at %.1f %%" % (
              len(miss), 100 * inside.mean(), 100 * (near == 1).mean(), 100 * (near == 2).mean(),
              100 * ((near >= 3) & (near <= 5)).mean(), 100 * ((near >= 6) & (near <= 15)).mean(),
              100 * (near > 15).mean(), 100 * same.mean()))
    print("    the right word is the second choice at %.1f %% of the misses, third to fifth at %.1f %%, lower at "
          "%.1f %%" % (100 * (rank == 2).mean(), 100 * ((rank >= 3) & (rank <= 5)).mean(), 100 * (rank > 5).mean()))
    among = lambda k: 100 * np.mean([bool(r["right"][np.argsort(-np.where(r["there"], r["two"][1:], -np.inf))[:k]].any())
                                     for r in rows])
    print("    of all the answers: the first word is among the first 2 choices at %.1f %%, among the first 5 at "
          "%.1f %%" % (among(2), among(5)))


def say_greedy(rows, probes, ll, part):
    by = {r["p"]["uuid"]: r for r in rows}
    written, greedy = [], []
    for p in probes:
        obj = p["obj"].encode()
        got = np.asarray(ll[p["at"]:p["at"] + p["length"]], dtype=np.float64) > HALF
        written.append(bool(got.all()))
        r = by.get(p["uuid"])
        if r is None:  # the answer does not begin with a word: counted by its bytes
            greedy.append(bool(got.all()))
            continue
        w = np.where(r["there"], r["two"][1:], -np.inf)
        k = obj.find(b" ") if b" " in obj else len(obj)
        greedy.append(bool(r["right"][int(w.argmax())]) and float(w.max()) > float(r["two"][0]) and bool(got[k:].all()))
    print("greedy (the %s half, %d answers): written (every byte more than a half) %.1f %%; the first choice is the "
          "first word and every byte after that word gets more than a half: %.1f %%" % (
              part, len(probes), 100 * np.mean(written), 100 * np.mean(greedy)))


def say_laws(rows, args):
    import search156

    class Paths:
        taken = os.path.join(POINTERS, "taken.jsonl")
        train = os.path.join(args.squad, "train-v1.1.json")
        dev = os.path.join(args.squad, "dev-v1.1.json")
        probes = os.path.join(HERE, "..", "stage145", "data", "school-probes.jsonl")

    _, train, _ = search156.load(Paths)
    triples, pagewords, places = [], [], []
    for page in train:
        ww = words_with(page["text"])
        pagewords.append(ww)
        at = {w[3]: i for i, w in enumerate(ww)}
        size = len(page["text"].encode())
        for _, q, a in page["asked"]:
            k = len(page["text"][:page["text"].find(a)].encode())
            while k not in at and k < size:  # the answer may begin with a byte that is not of a word
                k += 1
            if k in at:
                w = ww[at[k]]
                triples.append((q, w[2], w[0], w[1]))
                places.append((len(pagewords) - 1, at[k], q))
    starts = collections.Counter(t[1] for t in triples)
    common = {w for w, c in starts.most_common(400) if w and w[0].islower() and c >= 60}
    look = lambda w, prev, gap: before_of(prev, gap) + "|" + look_of(w, common)
    by, total = collections.defaultdict(collections.Counter), collections.Counter()
    for q, w, prev, gap in triples:
        for k in keys_of(q, 3):
            by[k][look(w, prev, gap)] += 1
        total[look(w, prev, gap)] += 1
    base = collections.Counter(look(w, prev, gap) for ww in pagewords for prev, gap, w, _ in ww)
    nb, kinds = sum(base.values()), len(set(total) | set(base))

    def kind(q, w, prev, gap):
        c = next((by[k] for k in keys_of(q, 3) if sum(by[k].values()) >= 30), total)
        l = look(w, prev, gap)
        return float(np.log(((c[l] + 0.5) / (sum(c.values()) + 0.5 * kinds)) / ((base[l] + 0.5) / (nb + 0.5 * kinds))))

    good, every = collections.Counter(), collections.Counter()
    for i, k, q in places:
        cells = cells_of([w[2] for w in pagewords[i]], content(q))
        every.update(cells)
        good[cells[k]] += 1
    ng, ne = sum(good.values()), sum(every.values())
    place = {c: float(np.log(((good[c] + 0.5) / (ng + 36.0)) / ((every[c] + 0.5) / (ne + 36.0)))) for c in every}
    lk, lp = [], []
    for r in rows:
        lk.append(np.array([kind(r["q"], w, p, g) if t else 0.0
                            for w, p, g, t in zip(r["words"], r["prevs"], r["gap"], r["there"])]))
        nq = len(words_with(r["q"]))
        idx = [j for j in range(len(r["words"])) if r["there"][j] and j >= nq]
        cells = cells_of([r["words"][j] for j in reversed(idx)], content(r["q"]))
        lr = np.zeros(len(r["words"]))
        for k, j in enumerate(reversed(idx)):
            lr[j] = place.get(cells[k], 0.0)
        lp.append(lr)

    def measure(add, T=1.0):
        first, half = [], []
        for i, r in enumerate(rows):
            lw = r["two"].copy()
            lw[1:] = np.where(r["there"], lw[1:] * T + add(i), -np.inf)
            w = np.exp(lw - np.logaddexp.reduce(lw))
            first.append(bool(r["right"][int(w[1:].argmax())]))
            half.append(float((w[1:] * r["right"]).sum()) > 0.5)
        return 100 * np.mean(first), 100 * np.mean(half)

    show = lambda pairs: "; ".join("%s: %.1f %% / %.1f %%" % ((name,) + m) for name, m in pairs)
    print("laws (the dev half, %d answers that begin with a word; counted over %d questions of the training set, no "
          "teaching): the first choice is the first word of the answer / the right words get more than a half of "
          "the weight" % (len(rows), len(triples)))
    print("    the device as it is: %.1f %% / %.1f %%" % measure(lambda i: 0.0))
    print("    the law of the kind of the answer, to the power: " + show(
        [("%.2f" % a, measure(lambda i, a=a: a * lk[i])) for a in (0.25, 0.5, 0.75, 1.0, 1.25)]))
    print("    the law of the place alone: " + show(
        [("%.2f" % a, measure(lambda i, a=a: a * lp[i])) for a in (0.25, 0.5, 0.75, 1.0)]))
    print("    both laws (the kind to the power 0.5): " + show(
        [("%.2f" % a, measure(lambda i, a=a: 0.5 * lk[i] + a * lp[i])) for a in (0.25, 0.5, 0.75)]))
    print("    a plain sharpening of the weights of the candidates (their logarithms times T): " + show(
        [("%.2f" % T, measure(lambda i: 0.0, T)) for T in (1.25, 1.5, 2.0, 3.0)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="dev", choices=("dev", "test"))
    ap.add_argument("--find", default=os.path.join(HERE, "..", "stage156", "data"), help="the data of stage 156")
    ap.add_argument("--counts", default=os.path.join(HERE, "..", "stage146", "data", "word-counts.npz"))
    ap.add_argument("--squad", help="the folder with train-v1.1.json and dev-v1.1.json (for --laws)")
    ap.add_argument("--laws", action="store_true")
    args = ap.parse_args()
    assert not args.laws or (args.part == "dev" and args.squad), "the laws are probed on the dev half only"
    with open(os.path.join(args.find, "find-probes.jsonl")) as fh:
        probes = [p for p in map(json.loads, fh) if p["part"] == args.part and p["cond"] == "given"]
    with open(os.path.join(args.find, "find8"), "rb") as fh:
        fh.seek(95 * 10 ** 6)
        text = fh.read()
    ll = np.load(os.path.join(args.find, "ll", "five.find.npy"), mmap_mode="r")
    say_words(probes, ll, args.part)
    rows = rows_of(args, [p for p in probes if ISW[p["obj"].encode()[0]]], text)
    say_misses(rows, text, args.part)
    say_greedy(rows, probes, ll, args.part)
    if args.laws:
        say_laws(rows, args)


if __name__ == "__main__":
    main()
