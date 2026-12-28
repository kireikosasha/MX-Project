"""Stage 192: what the misses are made of.  Nothing is taught and nothing is read anew: the answers that readers
left (stage177/span177.py read, stage176/gpt176.py) are sorted by how they miss the answers of people.

    exact        the answer is one of the answers of people (span175.norm)
    too long     it holds one of them as a run of words
    too short    it is a run of words of one of them
    a part       words in common, neither of the above
    nothing      no word in common

For the answers with nothing in common: where the answer stands in the paragraph of the page against the sentences
that hold an answer of people as written (a sentence ends at ". ", "! " or "? ").  By the first word of the
question.  For two readers: the questions both answer, one of them, neither.

    python miss192.py --text alone8 --probes alone-probes.jsonl --gold gold.json --part dev \
                      --answers blind=blind.alone.jsonl [gpt=gpt176.alone.jsonl]
    python miss192.py --text sole8 --probes sole-probes.jsonl --gold gold.json --part dev \
                      --answers blind=blind.sole.jsonl --own blind=blind.alone.jsonl
"""
import argparse
import collections
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage175"))
import span175  # noqa: E402

MB = 10 ** 6
MARK = b'<text xml:space="preserve">'
KINDS = ("exact", "too long", "too short", "a part", "nothing")
WHERE = ("in a sentence with an answer of people", "in a sentence next to one", "further in the paragraph",
         "not in the paragraph as written", "no answer of people in the paragraph as written")
FIRST = ("what", "who", "when", "where", "which", "why", "how many/much", "how", "in")


def inside(a, b):
    """Is the list of words a a run of the list b?"""
    return bool(a) and any(b[i:i + len(a)] == a for i in range(len(b) - len(a) + 1))


def kind_of(answer, golds):
    em, f1 = span175.scores_of(answer, golds)
    a = span175.norm(answer).split()
    gs = [span175.norm(g).split() for g in golds]
    if em:
        return "exact"
    if any(inside(g, a) for g in gs):
        return "too long"
    if any(inside(a, g) for g in gs):
        return "too short"
    return "a part" if f1 > 0 else "nothing"


def page_of(region, at):
    """The paragraph of the page and the question under it (the answer of the page begins at the byte at)."""
    a = region.rfind(MARK, 0, at) + len(MARK)
    q = region.rfind(b"\n\n", a, at)
    return span175.plain(region[a:q]), span175.plain(region[q + 2:at]).strip()


def sentences_with(para, cuts, text):
    out = set()
    if text:
        for m in re.finditer(re.escape(text), para):
            out.add(max(j for j in range(len(cuts) - 1) if cuts[j] <= m.start()))
    return out


def where_of(para, answer, golds):
    cuts = sorted(set([0] + [m.end() for m in re.finditer(r"[.!?] ", para)] + [len(para)]))
    held = set()
    for g in golds:
        held |= sentences_with(para, cuts, g)
    mine = sentences_with(para, cuts, answer)
    if not held:
        return WHERE[4]
    if not mine:
        return WHERE[3]
    if mine & held:
        return WHERE[0]
    return WHERE[1] if any(abs(i - j) == 1 for i in mine for j in held) else WHERE[2]


def first_of(question):
    words = question.lower().split(" ")
    if words[0] == "how" and len(words) > 1 and words[1] in ("many", "much"):
        return "how many/much"
    return words[0] if words[0] in FIRST else "another word"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True)
    ap.add_argument("--probes", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--part", required=True, choices=("dev", "test"))
    ap.add_argument("--answers", nargs="+", required=True, help="NAME=answers.jsonl, one reader or two")
    ap.add_argument("--own", nargs="*", default=[], help="NAME=answers.jsonl: the same readers under the own page")
    args = ap.parse_args()
    own = dict(spec.split("=", 1) for spec in args.own)
    gold = json.load(open(args.gold))
    with open(args.text, "rb") as fh:
        fh.seek(95 * MB)
        region = fh.read(5 * MB)
    probes = {}
    for line in open(args.probes):
        p = json.loads(line)
        if p["part"] == args.part:
            probes[p["uuid"]] = p
    pages = {u: page_of(region, p["at"]) for u, p in probes.items()}
    n = len(probes)
    sents = [len(set([0] + [m.end() for m in re.finditer(r"[.!?] ", pages[u][0])] + [len(pages[u][0])])) - 1
             for u in probes]
    print("MISS192 %s, the %s half: %d questions; a paragraph has %.1f sentences" % (
        os.path.basename(args.text), args.part, n, sum(sents) / n))
    kinds = {}
    for spec in args.answers:
        name, path = spec.split("=", 1)
        got = {}
        for line in open(path):
            r = json.loads(line)
            if r["uuid"] in probes:
                got[r["uuid"]] = r["answer"]
        assert set(got) == set(probes), "%s: %d answers of %d questions" % (name, len(got), n)
        kinds[name] = {u: kind_of(got[u], gold[u]) for u in probes}
        count = collections.Counter(kinds[name].values())
        print("%s:" % name)
        print("  " + "; ".join("%s %d (%.1f %%)" % (k, count[k], 100 * count[k] / n) for k in KINDS))
        where = collections.Counter(where_of(pages[u][0], got[u], gold[u]) for u in probes
                                    if kinds[name][u] == "nothing")
        m = max(sum(where.values()), 1)
        print("  the %d answers with nothing in common: %s" % (
            sum(where.values()), "; ".join("%s %d (%.1f %%)" % (w, where[w], 100 * where[w] / m) for w in WHERE)))
        held = [u for u in probes if where_of(pages[u][0], "", gold[u]) != WHERE[4]]
        exact = sum(1 for u in held if kinds[name][u] == "exact")
        rest = sum(1 for u in probes if kinds[name][u] == "exact") - exact
        print("  an answer of people stands in the paragraph as written at %d of %d questions (%.1f %%): exact at %d "
              "of them (%.1f %%), and at %d of the other %d" % (
                  len(held), n, 100 * len(held) / n, exact, 100 * exact / max(len(held), 1), rest, n - len(held)))
        if name in own:  # the same questions under the page of the question
            mine = {}
            for line in open(own[name]):
                r = json.loads(line)
                if r["uuid"] in probes:
                    mine[r["uuid"]] = span175.scores_of(r["answer"], gold[r["uuid"]])[0]
            rest = [u for u in probes if u not in set(held)]
            print("  under the own page the same %d questions: exact %.1f %%; the other %d: exact %.1f %%" % (
                len(held), 100 * sum(mine[u] for u in held) / max(len(held), 1), len(rest),
                100 * sum(mine[u] for u in rest) / max(len(rest), 1)))
        by = collections.defaultdict(collections.Counter)
        for u in probes:
            by[first_of(pages[u][1])][kinds[name][u]] += 1
        for w, c in sorted(by.items(), key=lambda kv: -sum(kv[1].values())):
            k = sum(c.values())
            print("  %-14s %4d questions: exact %5.1f %%, too long or too short %5.1f %%, nothing in common "
                  "%5.1f %%" % (w, k, 100 * c["exact"] / k, 100 * (c["too long"] + c["too short"]) / k,
                                100 * c["nothing"] / k))
    names = list(kinds)
    if len(names) == 2:
        a, b = names
        both = sum(1 for u in probes if kinds[a][u] == "exact" and kinds[b][u] == "exact")
        one = sum(1 for u in probes if kinds[a][u] == "exact" and kinds[b][u] != "exact")
        two = sum(1 for u in probes if kinds[a][u] != "exact" and kinds[b][u] == "exact")
        print("%s and %s: both exact at %d questions (%.1f %%), only %s at %d (%.1f %%), only %s at %d (%.1f %%), "
              "neither at %d (%.1f %%); one of the two at %.1f %%" % (
                  a, b, both, 100 * both / n, a, one, 100 * one / n, b, two, 100 * two / n, n - both - one - two,
                  100 * (n - both - one - two) / n, 100 * (both + one + two) / n))


if __name__ == "__main__":
    main()
