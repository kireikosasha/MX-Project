"""A look after stage 222: a vote of the files of the device, on the dev parts only.

The answers the readers gave in stages 212, 218 and 219 are saved for every question.  Here, for the dev parts, the
answer of the device is chosen by a vote of several files, and the share of right answers is printed.  The test
parts are never read: every row with part != "dev" is dropped when a file is loaded.

    python look-vote.py RESULTS PAGES LAW      (PAGES: stage222/data/pages.npz, LAW: stage222/law.json)
"""
import json
import os
import sys

import numpy as np

R = sys.argv[1]
os.environ["MX_RESULTS"] = R
sys.path.insert(0, os.path.join(R, "stage222"))
import page222 as P  # noqa: E402
from span175 import norm, scores_of  # noqa: E402

V = P.V
KINDS, SETS, OWN, NONE, SIX, NAME = P.KINDS, P.SETS, P.OWN, P.NONE, P.SIX, P.NAME
route = P.Route(os.path.join(R, "stage218/data/questions.npz"), sys.argv[2])
weight = P.weight_of(sys.argv[3])
with open(os.path.join(R, "stage175/data/gold.json")) as fh:
    gold = json.load(fh)
with open(os.path.join(R, "stage188/data/gold.json")) as fh:
    gold.update(json.load(fh))
with open(os.path.join(R, "stage218/data/gold-3.json")) as fh:
    gold.update(json.load(fh))


def load(folder, name):
    out = {}
    for t in ("alone", "o1", "o2", "o3"):
        f = os.path.join(R, folder, "%s.%s.jsonl" % (name, t))
        if not os.path.exists(f):
            continue
        with open(f) as fh:
            for line in fh:
                a = json.loads(line)
                if a["part"] == "dev":
                    out[a["uuid"]] = (a["answer"], float(a["logp"]))
    return out


files = {}
for k in KINDS:
    files[P.READER[k]] = load("stage218/data/answers", P.READER[k])
for k in OWN:
    files[k + "+"] = load("stage219/data/answers", k)
for name in ("w090", "glove"):
    files[name] = load("stage212/data/answers", name)
for name in ("mix", "net"):
    files[name] = load("stage209/data/answers", name)
print("files:", ", ".join("%s %d" % (k, len(v)) for k, v in files.items()))

idx = {c: route.at(c, "dev") for c in SETS}
pick = {c: route.route(idx[c], weight) for c in SETS}
ids = {c: [str(u) for u in route.uuid[idx[c]]] for c in SETS}
SKILL = [P.READER[k] for k in KINDS]


def right(c, answers):
    return np.array([scores_of(a, gold[u])[0] for u, a in zip(ids[c], answers)])


def routed(c):
    return [files[SKILL[p]][u][0] for u, p in zip(ids[c], pick[c])]


def vote(c, voters, own=1.0, by="count"):
    """The answer most files give; the file of the route counts for own files; a tie goes to the route."""
    out = []
    for u, p in zip(ids[c], pick[c]):
        mine = files[SKILL[p]][u][0]
        tally = {norm(mine): own}
        first = {norm(mine): mine}
        for v in voters:
            if v == SKILL[p] or u not in files[v]:
                continue
            a, lp = files[v][u]
            tally[norm(a)] = tally.get(norm(a), 0.0) + (1.0 if by == "count" else float(np.exp(lp)))
            first.setdefault(norm(a), a)
        best = max(tally.items(), key=lambda kv: (kv[1], kv[0] == norm(mine)))[0]
        out.append(first[best])
    return out


def table(label, fn):
    em = {c: 100.0 * float(right(c, fn(c)).mean()) for c in SETS}
    mid = lambda s: float(np.mean([em[x] for x in s]))  # noqa: E731
    print("  %-46s home %5.1f  four %5.1f  none %5.1f  six %5.1f   | %s" % (
        label, em["home"], mid(OWN), mid(NONE), mid(SIX), " ".join("%s %.1f" % (c, em[c]) for c in SIX)))


print("the dev parts, exact match (home 1587 questions; re 150, nq 150, drop 119, hotpot 150, bio 81, news 38)")
for name in files:
    have = [c for c in SETS if all(u in files[name] for u in ids[c])]
    print("  %-8s alone: %s" % (name, " ".join("%s %.1f" % (c, 100.0 * float(right(
        c, [files[name][u][0] for u in ids[c]]).mean())) for c in have)))
table("the route with the page (stage 222)", routed)
NINE = SKILL + [k + "+" for k in OWN]
for label, voters in (("five plain files", SKILL), ("nine files (with the rehearsal)", NINE),
                      ("words, w090, glove", ["words", "w090", "glove"]),
                      ("nine + w090 + glove", NINE + ["w090", "glove"]),
                      ("rehearsal files + words", ["words"] + [k + "+" for k in OWN]),
                      ("rehearsal + words + w090 + glove", ["words", "w090", "glove"] + [k + "+" for k in OWN]),
                      ("all with mix and net", NINE + ["w090", "glove", "mix", "net"])):
    for own in (1.0, 2.0, 3.0, 4.0):
        table("vote: %s, own x%g" % (label, own), lambda c, v=voters, o=own: vote(c, v, o))
