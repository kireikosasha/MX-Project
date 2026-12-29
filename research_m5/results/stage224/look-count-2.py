"""A look next to stage 224: a skill that is counted, not taught.  The DEV parts only.

The reader blind of the device (stage 177) gave every question of the five other sets its first 20 runs with their
shares (stage 202: data/runs/blind.o1.jsonl, blind.o2.jsonl).  Here the answer is chosen again among those runs with
counts made from the first K examples of the school of the kind (a question and the answer people gave), next to the
same counts of the home school:

    tokens    the hashed runs of tokens of the answer (the law of the route, stage 217): the sum of
              log P_kind(run) - log P_home(run)
    overlap   the share of the words of the run that stand in the question: none, some, all;
              log P_kind(bucket) - log P_home(bucket)

    score of a run = the logarithm of its share + L * tokens + M * overlap

No step of a school.  The kind of the question is taken as known.

    python look-count-2.py RESULTS SQUAD MRQA
"""
import gzip
import json
import os
import re
import sys

import numpy as np

R, SQUAD, MRQA = sys.argv[1:4]
os.environ["MX_RESULTS"] = R
sys.path.insert(0, os.path.join(R, "stage218"))
import route218 as V  # noqa: E402
from decide188 import pct, rows, scores_of  # noqa: E402

W = V.W
COUNTS = os.path.join(R, "stage146/data/word-counts.npz")
TOP, ORDER, ALPHA = 1000, 2, 0.1
KINDS = {"re": ("stage218/data/re-probes.jsonl", ["RelationExtraction.jsonl.gz"]),
         "nq": ("stage218/data/more-probes-1.jsonl", ["train/NaturalQuestionsShort.jsonl.gz"]),
         "hotpot": ("stage218/data/more-probes-2.jsonl", ["train/HotpotQA.jsonl.gz"])}
TESTS = {"re": "RelationExtraction", "nq": "NaturalQuestionsShort", "drop": "DROP", "hotpot": "HotpotQA",
         "bio": "BioASQ"}
WORD = re.compile(r"\w+")


def mrqa_questions(path, wanted):
    out = {}
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            for qa in row.get("qas", ()):
                if qa["qid"] in wanted:
                    out[qa["qid"]] = qa["question"]
    return out


def squad_questions(path, wanted):
    out = {}
    with open(path, encoding="utf-8") as fh:
        for art in json.load(fh)["data"]:
            for par in art["paragraphs"]:
                for qa in par["qas"]:
                    if qa["id"] in wanted:
                        out[qa["id"]] = qa["question"]
    return out


def grams(strings):
    tok, rank, look, at = V.tokens(strings, COUNTS)
    return W.Grams(dict(tok=tok, rank=rank, look=look, tok_at=at))


def logs_of(g, idx):
    c = np.bincount(g.take(TOP, ORDER, idx)[0], minlength=W.BUCKETS).astype(np.float64)
    return np.log((c + ALPHA) / (c.sum() + ALPHA * W.BUCKETS))


def bucket(run, question):
    words = [w.lower() for w in WORD.findall(run)]
    if not words:
        return 0
    asked = set(w.lower() for w in WORD.findall(question))
    n = sum(w in asked for w in words)
    return 0 if n == 0 else 2 if n == len(words) else 1


def overlap_logs(pairs):
    c = np.full(3, 0.5)
    for q, a in pairs:
        c[bucket(a, q)] += 1
    return np.log(c / c.sum())


# the schools: the examples as they stand in the text
school = {}
for k, (probes, files) in KINDS.items():
    ex = [(r["uuid"], r["obj"]) for r in rows(os.path.join(R, probes))]
    qs = {}
    for f in files:
        qs.update(mrqa_questions(os.path.join(MRQA, f), set(u for u, _ in ex)))
    school[k] = [(qs[u], a) for u, a in ex if u in qs]
    print("the school of %s: %d examples (%d with their question found)" % (k, len(ex), len(school[k])))
ex = [(r["uuid"], r["obj"]) for r in rows(os.path.join(R, "stage164/data/shuf-probes.jsonl")) if r["split"] == "test"]
qs = squad_questions(os.path.join(SQUAD, "train-v1.1.json"), set(u for u, _ in ex))
school["home"] = [(qs[u], a) for u, a in ex if u in qs][:3000]
print("the school of the home: %d examples are taken" % len(school["home"]))

# the runs of the reader, the dev parts
runs = {}
for t in ("o1", "o2"):
    for r in rows(os.path.join(R, "stage202/data/runs/blind.%s.jsonl" % t)):
        if r["part"] == "dev":
            runs[r["uuid"]] = r
with open(os.path.join(R, "stage188/data/gold.json")) as fh:
    gold = json.load(fh)
asked = {}
for c, name in TESTS.items():
    asked.update(mrqa_questions(os.path.join(MRQA, name + ".jsonl.gz"), set(u for u, r in runs.items()
                                                                              if r["cond"] == c)))
print("the dev parts: %d questions, %d with their question found" % (len(runs), len(asked)))


def matched(g, own_idx, home_idx):
    """log P_kind(run) - log P_home(run) with the counts of the home scaled to the total of the kind: a run seen in
    neither school counts for nothing."""
    ck = np.bincount(g.take(TOP, ORDER, own_idx)[0], minlength=W.BUCKETS).astype(np.float64)
    ch = np.bincount(g.take(TOP, ORDER, home_idx)[0], minlength=W.BUCKETS).astype(np.float64)
    ch *= ck.sum() / ch.sum()
    return np.log((ck + ALPHA) / (ch + ALPHA))


def length_logs(answers):
    c = np.full(6, 0.5)
    for a in answers:
        c[min(len(WORD.findall(a)), 6) - 1 if WORD.findall(a) else 0] += 1
    return np.log(c / c.sum())


def length_of(s):
    n = len(WORD.findall(s))
    return min(n, 6) - 1 if n else 0


LAMBDAS = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0)
for K in (64, 256, 1024, 0):
    print()
    print("the first %s examples of a school (the home: 3000); columns: the sum over the runs of the answer, the "
          "same with the length of the answer, the mean over the runs, the same with the length" % (K or "all"))
    home = school["home"]
    for k in KINDS:
        own = school[k][:K] if K else school[k]
        ga = grams([a for _, a in own] + [a for _, a in home])
        d_tok = matched(ga, np.arange(len(own)), np.arange(len(own), len(own) + len(home)))
        d_len = length_logs([a for _, a in own]) - length_logs([a for _, a in home])
        ids = [u for u, r in runs.items() if r["cond"] == k]
        cands = [s for u in ids for s, _ in runs[u]["top"]]
        at = np.concatenate([[0], np.cumsum([len(runs[u]["top"]) for u in ids])])
        gc = grams(cands)
        f, o = gc.take(TOP, ORDER, np.arange(len(cands)))
        tok = np.bincount(o, weights=d_tok[f], minlength=len(cands))
        mean = tok / np.maximum(np.bincount(o, minlength=len(cands)), 1)
        ln = np.array([d_len[length_of(s)] for s in cands])
        lp = np.array([l for u in ids for _, l in runs[u]["top"]])
        em = np.array([[scores_of(s, gold[u])[0] for s, _ in runs[u]["top"]] + [0] * (20 - len(runs[u]["top"]))
                       for u in ids], dtype=np.float64)
        print("  %s (%d questions; the length counts of the kind (1, 2, 3, 4, 5, 6+ words) %s, of the home %s):" % (
            k, len(ids), "/".join("%.2f" % v for v in np.exp(length_logs([a for _, a in own]))),
            "/".join("%.2f" % v for v in np.exp(length_logs([a for _, a in home])))))
        print("    %-8s %8s %8s %8s %8s" % ("L", "sum", "sum+len", "mean", "mean+len"))
        for lam in LAMBDAS:
            line = []
            for score in (lp + lam * tok, lp + lam * tok + ln, lp + 4 * lam * mean, lp + 4 * lam * mean + ln):
                right = [em[i, int(np.argmax(score[at[i]:at[i + 1]]))] for i in range(len(ids))]
                line.append(100.0 * float(np.mean(right)))
            print("    %-8g %s" % (lam, " ".join("%8.1f" % v for v in line)))
