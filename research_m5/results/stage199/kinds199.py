"""A look after the run of stage 199 (no rule was named for it): what the misses on the questions of other people
are made of.  For every set of stage 188 and every reader named, the answers kept are sorted: right; longer (the
answer holds an answer people gave); shorter (an answer people gave holds it); overlaps; elsewhere; empty.  An
answer at a wrong place (overlaps or elsewhere) is also asked a plain thing: is it a thing of the kind of the
answer people gave -- a number or a date (it has a digit), a name (its first word that is not an article begins with
a capital), or a common word.  Next to the share of the answers of another kind stands the share there would be
were the kind picked with no look at the question (the kinds of the wrong answers and of their questions taken as
they are, but apart).  Nothing is read by a reader here: the answers are the answers kept by the stages.

    python kinds199.py --text T1 T2 --probes P1 P2 --gold gold.json --part test
                       --reader NAME=PATTERN [NAME=PATTERN ...] [--show N]

PATTERN is the file of the answers with {} in the place of o1 and o2.  --show N prints the first N questions of a
set where the first reader named is wrong and the last one is right, with the end of the page.
"""
import argparse
import collections
import json
import re
import string

OPEN = '<text xml:space="preserve">'
KINDS = ("right", "longer", "shorter", "overlaps", "elsewhere", "empty")


def norm(s):
    """as SQuAD scores an answer: small letters, no punctuation, no articles, single spaces"""
    s = "".join(ch for ch in s.lower() if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def shares(a, g):
    a, g = norm(a).split(), norm(g).split()
    return sum((collections.Counter(a) & collections.Counter(g)).values())


def kind(answer, golds):
    a = norm(answer)
    if not a:
        return "empty"
    gs = [norm(g) for g in golds]
    if a in gs:
        return "right"
    if any(g and (" " + g + " ") in (" " + a + " ") for g in gs):
        return "longer"
    if any((" " + a + " ") in (" " + g + " ") for g in gs):
        return "shorter"
    if max(shares(answer, g) for g in golds) > 0:
        return "overlaps"
    return "elsewhere"


def thing(s):
    if any(ch.isdigit() for ch in s):
        return "number"
    words = [w.strip(string.punctuation) for w in s.split()]  # a reader that writes may begin with a mark
    words = [w for w in words if w and w.lower() not in ("the", "a", "an")]
    if words and words[0][:1].isupper():
        return "name"
    return "common"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", nargs=2, required=True, help="the two texts of stage 188")
    ap.add_argument("--probes", nargs=2, required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--part", default="test", choices=("test", "dev"))
    ap.add_argument("--reader", nargs="+", required=True, help="NAME=PATTERN, {} stands for o1 and o2")
    ap.add_argument("--show", type=int, default=0)
    ap.add_argument("--window", type=int, default=95_000_000, help="where the pages begin in a text")
    args = ap.parse_args()
    readers = [r.split("=", 1) for r in args.reader]
    with open(args.gold) as fh:
        gold = json.load(fh)
    print("What the answers on the questions of other people are, the %s part (kept answers; a look, no rule)"
          % args.part)
    print()
    for k, name in enumerate(("o1", "o2")):
        with open(args.probes[k]) as fh:
            probes = [json.loads(line) for line in fh]
        got = {}
        for who, pattern in readers:
            with open(pattern.replace("{}", name)) as fh:
                got[who] = {r["uuid"]: r["answer"] for r in map(json.loads, fh)}
        sets = collections.OrderedDict()
        for p in probes:
            if p["part"] == args.part:
                sets.setdefault(p["relation"], []).append(p)
        with open(args.text[k], "rb") as text:
            for title, rows in sets.items():
                rows = [p for p in rows if all(p["uuid"] in got[who] for who, _ in readers)]
                n = len(rows)
                if not n:
                    continue
                tab = {who: collections.Counter() for who, _ in readers}
                same = {who: collections.Counter() for who, _ in readers}
                pairs = {who: collections.Counter() for who, _ in readers}
                asked, sizes, lines = collections.Counter(), [], []
                for p in rows:
                    u = p["uuid"]
                    back = min(p["at"], 60000)
                    text.seek(args.window + p["at"] - back)
                    before = text.read(back).decode("utf-8", "replace")
                    page, _, question = before[before.rfind(OPEN) + len(OPEN):].rpartition("\n\n")
                    sizes.append(len(page.split()))
                    asked[thing(gold[u][0])] += 1
                    ks = {}
                    for who, _ in readers:
                        ks[who] = kind(got[who][u], gold[u])
                        tab[who][ks[who]] += 1
                        if ks[who] in ("overlaps", "elsewhere"):
                            same[who][thing(got[who][u]) == thing(gold[u][0])] += 1
                            pairs[who][(thing(got[who][u]), thing(gold[u][0]))] += 1
                    first, last = readers[0][0], readers[-1][0]
                    if len(lines) < args.show and ks[first] != "right" and ks[last] == "right":
                        lines.append("    %s | people: %s | %s: %s | %s: %s\n      the page ends: %s" % (
                            question.strip()[:120], gold[u][0][:40], first, got[first][u][:50], last,
                            got[last][u][:50], " ".join(page[-220:].split())))
                print("%s: %d questions; a page of %d words in the middle; the answers people gave: %s" % (
                    title, n, sorted(sizes)[n // 2], ", ".join(
                        "%s %.1f %%" % (key, 100 * v / n) for key, v in asked.most_common())))
                for who, _ in readers:
                    wrong = sum(same[who].values())
                    # were the kind of the answer picked with no look at the question: one minus the sum over the
                    # kinds of (the share of the wrong answers of the kind) x (the share of their questions of it)
                    blind = 1 - sum(
                        sum(v for (x, _), v in pairs[who].items() if x == key)
                        * sum(v for (_, y), v in pairs[who].items() if y == key)
                        for key in ("number", "name", "common")) / max(wrong, 1) ** 2
                    print("  %-9s %s; at a wrong place %.1f %% of the questions, of them a thing of another kind "
                          "%.1f %% (%.1f %% of the questions; picked with no look at the question it would be "
                          "%.1f %%)" % (
                              who, ", ".join("%s %.1f" % (key, 100 * tab[who][key] / n) for key in KINDS),
                              100 * wrong / n, 100 * same[who][False] / max(wrong, 1), 100 * same[who][False] / n,
                              100 * blind))
                for line in lines:
                    print(line)
                print()


if __name__ == "__main__":
    main()
