"""A look before stage 228 (the dev parts only, no rule): width as a vote.  Several small readers, each taught in the
same school with another dictionary or cell under it, answer the same question; the answer with the largest sum of
their shares wins.  Nothing is taught and nothing is read anew: the answers are those their stages kept.

    python -B vote228.py
"""
import json
import re
import string
import os
import sys

import numpy as np

M5 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..") + "/"
sys.path.insert(0, M5 + "results/stage188")
from decide188 import scores_of  # noqa: E402

R = M5 + "results/"
READERS = (("words", R + "stage208/data/answers/words.%s.jsonl", "no net, the dictionary of 900 MB"),
           ("w090", R + "stage212/data/answers/w090.%s.jsonl", "no net, the dictionary of 90 MB"),
           ("glove", R + "stage212/data/answers/glove.%s.jsonl", "no net, GloVe"),
           ("mix", R + "stage209/data/answers/mix.%s.jsonl", "a cell on words, 90 MB"),
           ("cell", R + "stage216/data/work/rungs/256-356-1/answers/reader.%s.jsonl", "a cell on words, 356 MB"))
gold = {}
for path in (R + "stage175/data/gold.json", R + "stage188/data/gold.json"):
    with open(path) as fh:
        gold.update(json.load(fh))


def norm(s):
    s = "".join(c for c in s.lower() if c not in set(string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


ans = {}
for name, path, _ in READERS:
    for text in ("alone", "o1", "o2"):
        with open(path % text) as fh:
            for line in fh:
                r = json.loads(line)
                if r["part"] == "dev" and r["uuid"] in gold:
                    ans.setdefault((text, r["cond"] if text != "alone" else "home", r["uuid"]), {})[name] = (
                        r["answer"], r["logp"])
groups = {}
for (text, cond, u), a in ans.items():
    if len(a) == len(READERS):
        groups.setdefault(cond, []).append((u, a))
print("the dev parts: " + ", ".join("%s %d" % (c, len(v)) for c, v in groups.items()))
TEAMS = (("words",), ("w090",), ("glove",), ("mix",), ("cell",), ("words", "w090", "glove"),
         ("words", "w090", "glove", "mix"), ("words", "w090", "glove", "mix", "cell"), ("mix", "cell"),
         ("words", "cell"))


def vote(a, team, how):
    tally, first = {}, {}
    for name in team:
        s, lp = a[name]
        k = norm(s)
        tally[k] = tally.get(k, 0.0) + (float(np.exp(lp)) if how == "share" else 1.0 + 1e-3 * float(np.exp(lp)))
        first.setdefault(k, s)
    return first[max(tally, key=tally.get)]


conds = ["home"] + [c for c in groups if c != "home"]
print("%-34s %s   the middle of the five" % ("", "  ".join("%6s" % c for c in conds)))
for how in ("share", "count"):
    for team in TEAMS:
        if how == "count" and len(team) < 3:
            continue
        row = [100 * np.mean([scores_of(vote(a, team, how), gold[u])[0] for u, a in groups[c]]) for c in conds]
        print("%-34s %s   %.1f" % (("+".join(team) + (" (by count)" if how == "count" else ""))[:34],
                                   "  ".join("%6.1f" % x for x in row), np.mean(row[1:])))
# how often the readers agree, and how often one of them is right
for c in conds:
    one = np.mean([max(scores_of(a[n][0], gold[u])[0] for n in a) for u, a in groups[c]])
    same = np.mean([len({norm(a[n][0]) for n in a}) == 1 for u, a in groups[c]])
    print("%s: one of the five is right at %.1f %%, all five say the same at %.1f %%" % (c, 100 * one, 100 * same))
