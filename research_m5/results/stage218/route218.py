"""Stage 218: five files of skill on the device with no net, and what a wrong turn of the route costs.

Stage 217: three files of a reader (the home, NaturalQuestions, HotpotQA) and a counted route answer as one school
of several sets does; but the route does not hold ten kinds apart -- the questions people wrote from a page are
mixed up, and it was not measured what such a mistake costs.  Here the device has no net under the reader (stage
208: what is said of a word by the counted dictionary, its look and its letters) and five files:

    words    the reader of stage 208, taught on the questions of SQuAD (the home)
    nq       words taught further on the school text of NaturalQuestionsShort (more8-1 of stage 199)
    hotpot   ... of HotpotQA (more8-2)
    news     ... of NewsQA (more8-3)
    re       ... of RelationExtraction (re8 of this stage: 1 018 questions outside the test of stage 188)

The route is the route of stage 217 as it was written down there (law.json: the runs of 1..2 tokens of a question,
a word outside the 1000 most frequent words of the library replaced by its look, counted in 32768 counters; a
question goes to the file under whose counts it is the most likely); the signature of a file is counted from the
first SIGN questions of its school (all of them when the school has fewer).  Nothing of the route is chosen here.

One number is chosen, on the dev parts only: the margin of the home.  The home file is the reader of everything the
device has no file for, so a question may be asked to leave it only when another signature is nearer by a margin:
MARGIN is added to the score of the home file (the logarithm of the likelihood of the question under its counts).
The run with --part dev tries the margins of MARGINS and writes down the one under which the device answers the
most on the dev parts -- the middle of two numbers: the home, and the questions of the four sets with a file taken
together (the dev part of NewsQA is 38 questions; a middle of the four sets would hang on them); the first of equal
ones, so 0 (no margin) wins a tie.  The rule M of --part test reads the device with that margin.

    python -I route218.py describe --out questions.npz --squad FOLDER --train FOLDER --mrqa FOLDER
                                   --probes-re re-probes.jsonl --probes-news other-probes-3.jsonl
    python -I route218.py decide --questions questions.npz --part dev|test --answers FOLDER --gold-news gold-3.json
                                 --margin margin.json [--trial] [--route-only] [--was questions.npz of stage 217]

describe: the questions of the five schools and of the texts that are asked, as lines of tokens.  decide: the route
chooses one of the five answers kept for every question; --part dev chooses the margin of the home, --part test
reads the rules F, R, M, C, U of README.
--trial: only the questions every reader has answered (a check of the glue, no rule).  --route-only: where the
questions go, no answer is read.
"""
import argparse
import json
import math
import os
import sys
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.environ.get("MX_RESULTS") or os.path.join(HERE, "..")
for _d in ("stage146", "stage217"):
    sys.path.insert(0, os.path.join(R, _d))
import route217 as W  # noqa: E402  (it puts stages 188 and 208 on the path; decide188 puts stage 175)
from decide188 import pct, rows, scores_of  # noqa: E402


def chance(a, b):
    """decide188.chance in whole numbers: the sum of the combinations and 2 ** n do not fit a float once more than
    1023 pairs differ (the run of 29 December fell there, after its rules were printed)."""
    n, k = a + b, min(a, b)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


KINDS = ("home", "nq", "hotpot", "news", "re")  # the kinds the device has a file for, and the files
READER = {"home": "words", "nq": "nq", "hotpot": "hotpot", "news": "news", "re": "re"}
SETS = ("home", "re", "nq", "drop", "hotpot", "bio", "news")
TEXT = {"home": "alone", "re": "o1", "nq": "o1", "drop": "o1", "hotpot": "o2", "bio": "o2", "news": "o3"}
NAME = dict(W.NAME)
FILES = {"nq": "NaturalQuestionsShort", "hotpot": "HotpotQA", "news": "NewsQA"}
SIGN, SMALL = W.SIGN, W.SMALL
CELL_GAIN = 15.3            # stage 210: what a file of a kind gives over blind on its set, the middle of the two sets
LIES, LIES_NOT = 11.5, 6.1  # F: three quarters and two fifths of it
PAYS = 2.0                  # R: as in stage 217
CHEAP, DEAR, ENOUGH = 5.0, 15.0, 200  # C
HARMS = 1.5                 # U
MARGINS = (0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0)  # M: what is added to the score of the home file
OWN, NONE = ("re", "nq", "hotpot", "news"), ("drop", "bio")
SIX = ("re", "nq", "drop", "hotpot", "bio", "news")


def tokens(questions, counts_path):
    """The lines of tokens of route217.describe: a word as it is written, its place among the words of the library
    by how often it stands there, its look; a sign; a mark at the beginning and at the end."""
    import point146

    counts = np.load(counts_path)
    by = np.argsort(-counts["cnt"].astype(np.int64), kind="stable")
    place = np.empty(len(by), dtype=np.int64)
    place[by] = np.arange(len(by))
    srt = np.argsort(counts["uniq"], kind="stable")
    sorted_ids = counts["uniq"][srt]
    lines, known = [], {}
    for q in questions:
        lines.append(W.TOKEN.findall(q.encode("utf-8")))
        for t in lines[-1]:
            if point146.IS_WORD[t[0]]:
                known.setdefault(t[:point146.MAXLEN], len(known))
    cut = sorted(known, key=known.get)
    buf = np.frombuffer(b"".join(cut), dtype=np.uint8)
    run = np.array([len(w) for w in cut], dtype=np.int64)
    at = np.concatenate([[0], np.cumsum(run)[:-1]])
    own = point146.word_ids(buf, at, run)
    pos = np.minimum(np.searchsorted(sorted_ids, own), len(sorted_ids) - 1)
    rank_of = np.where(sorted_ids[pos] == own, place[srt[pos]], 1 << 40)

    def look(w):
        if w.isdigit():
            return b"#year" if len(w) == 4 else b"#num"
        if w[:1].isupper():
            return b"#CAPS" if len(w) > 1 and w.isupper() else b"#Cap"
        return b"#word"

    tok, rank, looks, tok_at = [], [], [], [0]
    for line in lines:
        tok.append(1)
        rank.append(-1)
        looks.append(1)
        for t in line:
            word = bool(point146.IS_WORD[t[0]])
            tok.append(zlib.crc32(t) + 16)
            rank.append(int(rank_of[known[t[:point146.MAXLEN]]]) if word else -1)
            looks.append(zlib.crc32(look(t)) + 16 if word else tok[-1])
        tok.append(2)
        rank.append(-1)
        looks.append(2)
        tok_at.append(len(tok))
    return (np.array(tok, dtype=np.int64), np.array(rank, dtype=np.int64), np.array(looks, dtype=np.int64),
            np.array(tok_at, dtype=np.int64))


def describe(args):
    out = []  # (kind, role, uuid, question)

    def school(kind, probes, texts):
        ids = W.unique(p["uuid"] for p in rows(probes) if p["split"] == "test")
        missing = [u for u in ids if u not in texts]
        assert not missing, (kind, len(missing))
        out.extend((kind, "school", u, texts[u]) for u in ids)

    school("home", os.path.join(R, "stage164/data/shuf-probes.jsonl"),
           W.squad(os.path.join(args.squad, "train-v1.1.json")))
    for n, kind in enumerate(("nq", "hotpot", "news"), 1):
        probes = os.path.join(R, "stage210/data/more-probes-%d.jsonl" % n)
        want = set(p["uuid"] for p in rows(probes))
        school(kind, probes, dict(W.mrqa(os.path.join(args.train, FILES[kind] + ".jsonl.gz"), want)))
    want = set(p["uuid"] for p in rows(args.probes_re))
    school("re", args.probes_re, dict(W.mrqa(os.path.join(args.mrqa, "RelationExtraction.jsonl.gz"), want)))
    dev = W.squad(os.path.join(args.squad, "dev-v1.1.json"))
    for p in rows(os.path.join(R, "stage162/data/alone-probes.jsonl")):
        out.append(("home", p["part"], p["uuid"], dev[p["uuid"]]))
    asked = {}
    for path in (os.path.join(R, "stage188/data/other-probes-1.jsonl"),
                 os.path.join(R, "stage188/data/other-probes-2.jsonl"), args.probes_news):
        for p in rows(path):
            asked[p["uuid"]] = (p["cond"], p["part"])
    names = [(short, name) for short, name, _ in W.SETS] + [("news", "NewsQA")]
    for short, name in names:
        want = set(u for u, (c, _) in asked.items() if c == short)
        got = dict(W.mrqa(os.path.join(args.mrqa, name + ".jsonl.gz"), want))
        assert len(got) == len(want), (short, len(got), len(want))
        for u, (c, part) in asked.items():  # in the order of the texts
            if c == short:
                out.append((short, part, u, got[u]))
    assert not set(o[2] for o in out if o[1] == "school") & set(o[2] for o in out if o[1] != "school")
    tok, rank, looks, tok_at = tokens([o[3] for o in out], args.counts)
    np.savez(args.out, kind=np.array([o[0] for o in out]), role=np.array([o[1] for o in out]),
             uuid=np.array([o[2] for o in out]), tok=tok, rank=rank, look=looks, tok_at=tok_at)
    print("ROUTE218 describe: %d questions, %d tokens, a word is among the 1000 most frequent words of the library "
          "at %.1f %% of the places; kept in %s" % (len(out), len(tok), 100 * np.mean(rank[rank >= 0] < 1000), args.out))
    for kind in SETS:
        got = {}
        for o in out:
            if o[0] == kind:
                got[o[1]] = got.get(o[1], 0) + 1
        print("  %-22s %s" % (NAME[kind] + ":", ", ".join("%s %d" % kv for kv in sorted(got.items()))))


def decide(args):
    z = np.load(args.questions)
    kind, role, uuid = z["kind"], z["role"], z["uuid"]
    grams = W.Grams(z)
    with open(args.law) as fh:
        chosen = json.load(fh)
    assert chosen["desc"] == "tokens" and chosen["sign"] == SIGN and chosen["small"] == SMALL, chosen
    law = chosen["law"]

    def at(k, *roles):
        return np.flatnonzero((kind == k) & np.isin(role, roles))

    school = {k: at(k, "school") for k in KINDS}

    _, top, order, alpha = law.split(":")
    top, order, alpha = int(top), int(order), float(alpha)

    def scores(sign, asked, kinds=KINDS):
        """[questions, files]: the logarithm of the likelihood of a question under the counts of every file -- what
        route217.Grams.route takes the largest of."""
        logp = []
        for k in kinds:
            c = np.bincount(grams.take(top, order, school[k][:sign])[0], minlength=W.BUCKETS).astype(np.float64)
            logp.append(np.log((c + alpha) / (c.sum() + alpha * W.BUCKETS)))
        f, o = grams.take(top, order, asked)
        return np.stack([np.bincount(o, weights=lp[f], minlength=len(asked)) for lp in logp], 1).astype(
            np.float64).reshape(len(asked), len(kinds))

    def route(sign, asked, kinds=KINDS, margin=0.0):
        s = scores(sign, asked, kinds)
        s[:, 0] += margin  # the home file is the first
        return s.argmax(1)

    print("Stage 218: five files of skill on the device with no net (words of stage 208 and words taught further on "
          "one set each), the route of stage 217 as it is (%s; a signature is counted from the first %d questions "
          "of a school)" % (law, SIGN))
    print("  the schools: %s" % ", ".join("%s %d questions" % (NAME[k], len(school[k])) for k in KINDS))
    if args.was and os.path.exists(args.was):  # the same tokens as stage 217 saw: its three files, its questions
        old = np.load(args.was)
        og = W.Grams(old)
        okind, orole, ouuid = old["kind"], old["role"], old["uuid"]
        same = total = 0
        for k in ("home",) + W.FIVE:
            mine = at(k, "dev")
            theirs = np.flatnonzero((okind == k) & (orole == "dev"))
            a = dict(zip(uuid[mine], route(SIGN, mine, W.HOLD)))
            b = dict(zip(ouuid[theirs], og.route(
                law, [np.flatnonzero((okind == h) & (orole == "school"))[:SIGN] for h in W.HOLD], theirs)))
            assert set(a) == set(b), k
            same += sum(a[u] == b[u] for u in a)
            total += len(a)
        print("  the tokens are the tokens of stage 217: with its three files the route gives the same file to %d of "
              "%d questions of the dev parts" % (same, total))
        assert same == total
    part = args.part
    idx = {c: at(c, part) for c in SETS}
    pick = {c: route(SIGN, idx[c]) for c in SETS}
    few = {c: route(SMALL, idx[c]) for c in SETS}
    if args.route_only:
        # the design questions: the dev parts and the questions of the schools after the first SIGN ones
        print("  where the questions go (no answer is read): the dev parts and the tails of the schools")
        print("    %-22s %5s  %s" % ("", "", "  ".join("%8s" % k for k in KINDS)))
        for c in SETS:
            ix = at(c, "dev")
            p = route(SIGN, ix)
            print("    %-22s %5d  %s" % (NAME[c] + " (dev):", len(ix), "  ".join(
                "%7.1f%%" % (100 * float((p == i).mean())) for i in range(len(KINDS)))))
        for k in KINDS:
            ix = school[k][SIGN:]
            if len(ix):
                p = route(SIGN, ix)
                print("    %-22s %5d  %s" % (NAME[k] + " (tail):", len(ix), "  ".join(
                    "%7.1f%%" % (100 * float((p == i).mean())) for i in range(len(KINDS)))))
        for sign in (SMALL, SIGN):
            each = []
            for i, k in enumerate(KINDS):
                ix = np.concatenate([at(k, "dev"), school[k][SIGN:]])
                each.append(100 * float((route(sign, ix) == i).mean()))
            print("    signatures of %d questions, the share that goes to the own file (%s): %s; in the middle %.1f %%"
                  % (sign, ", ".join(KINDS), ", ".join("%.1f" % v for v in each), float(np.mean(each))))
        return

    with open(os.path.join(R, "stage175/data/gold.json")) as fh:
        gold = json.load(fh)
    with open(os.path.join(R, "stage188/data/gold.json")) as fh:
        gold.update(json.load(fh))
    with open(args.gold_news) as fh:
        gold.update(json.load(fh))
    readers = [READER[k] for k in KINDS]
    said = {w: {} for w in readers}
    for w in readers:
        for t in ("alone", "o1", "o2", "o3"):
            for a in rows(os.path.join(args.answers, "%s.%s.jsonl" % (w, t))):
                said[w][a["uuid"]] = a
    if args.trial:  # only the questions every reader has answered
        for c in SETS:
            ok = np.array([all(str(u) in said[w] for w in readers) for u in uuid[idx[c]]], dtype=bool)
            idx[c], pick[c], few[c] = idx[c][ok], pick[c][ok], few[c][ok]
    marks = {c: {w: np.array([scores_of(said[w][str(u)]["answer"], gold[str(u)]) for u in uuid[idx[c]]]).reshape(-1, 2)
                 for w in readers} for c in SETS}
    if part == "dev":  # the margin of the home is chosen
        table = []
        for m in MARGINS:
            right = {}
            for c in ("home",) + OWN:
                p = route(SIGN, idx[c], margin=m)
                right[c] = np.stack([marks[c][w][:, 0] for w in readers])[p, np.arange(len(p))]
            four = np.concatenate([right[c] for c in OWN])
            home, four = pct(right["home"]) if len(right["home"]) else 0.0, pct(four) if len(four) else 0.0
            table.append((m, home, four, (home + four) / 2))
        best = max(table, key=lambda r: (round(r[3], 9), -r[0]))
        with open(args.margin, "w") as fh:
            json.dump({"margin": best[0], "table": table, "trial": bool(args.trial)}, fh)
        print("  the margin of the home on the dev parts (the margin: at home, the questions of the four sets with a "
              "file taken together, the middle of the two): %s; chosen %.1f -- written to %s" % ("; ".join(
                  "%.1f: %.1f, %.1f, %.2f" % r for r in table), best[0], os.path.basename(args.margin)))
    with open(args.margin) as fh:
        margin = json.load(fh)["margin"]
    held = {c: route(SIGN, idx[c], margin=margin) for c in SETS}
    got, em, f1 = {}, {}, {}
    for c in SETS:
        keys = [str(u) for u in uuid[idx[c]]]
        g = dict(marks[c])
        stack = np.stack([g[w] for w in readers])
        n = np.arange(len(keys))
        g["route"] = stack[pick[c], n]
        g["margin"] = stack[held[c], n]
        g["route-256"] = stack[few[c], n]
        g["known"] = g[READER.get(c, "words")]
        g["route-3"] = stack[route(SIGN, idx[c], W.HOLD), n] if len(keys) else g["route"]
        g["any"] = stack.max(0)
        got[c] = g
        em[c] = {w: pct(m[:, 0]) if len(m) else float("nan") for w, m in g.items()}
        f1[c] = {w: pct(m[:, 1]) if len(m) else float("nan") for w, m in g.items()}

    def middle(who, shorts, table=em):
        return float(np.mean([table[s][who] for s in shorts]))

    cols = readers + ["route", "margin", "known"]
    print()
    print("  the %s parts, the exact match: every file of the device; route -- the answer of the file whose signature "
          "is the nearest to the question; margin -- the same with %.1f added to the score of the home file; known -- "
          "the file of the set when the set is known (words where there is none); then what part of the questions "
          "the route gives to every file" % (part, margin))
    print("    %-22s %5s  %s    %s" % ("", "", "  ".join("%8s" % w for w in cols), "  ".join("%7s" % w for w in readers)))
    for c in SETS:
        print("    %-22s %5d  %s    %s" % (
            NAME[c] + ":", len(idx[c]), "  ".join("%8.1f" % em[c][w] for w in cols),
            "  ".join("%6.0f%%" % (100 * float((pick[c] == i).mean()) if len(pick[c]) else float("nan"))
                      for i in range(len(KINDS)))))
    for label, shorts in (("four sets with a file", OWN), ("two sets with no file", NONE), ("the six sets", SIX)):
        print("    %-22s %5s  %s" % (label + ":", "", "  ".join("%8.1f" % middle(w, shorts) for w in cols)))
    print()
    if part == "dev" or args.trial:
        print("  %s: no rule is read" % ("a trial" if args.trial else "the dev parts"))
    else:
        gains = {s: em[s][READER[s]] - em[s]["words"] for s in OWN}
        gain = (gains["nq"] + gains["hotpot"]) / 2
        print("  F: %s (a file of a kind gives %+.1f over words on NaturalQuestions and %+.1f on HotpotQA, %+.1f in the "
              "middle; over the cell it gave %+.1f in stage 210; %.1f and more -- as well, %.1f and less -- worse)" % (
                  "a skill lies down as a file on the device with no net as well as over the cell" if gain >= LIES else
                  "a skill lies down as a file on the device with no net worse than over the cell" if gain <= LIES_NOT
                  else "a skill lies down as a file on the device with no net in part",
                  gains["nq"], gains["hotpot"], gain, CELL_GAIN, LIES, LIES_NOT))
        loss = em["home"]["route"] - em["home"]["words"]
        gap = middle("route", OWN) - middle("known", OWN)
        kept, found = loss > -PAYS, gap > -PAYS
        print("  R: %s (at home the device with the route answers %.1f %% against %.1f %% of words alone, %+.1f: %s; "
              "on the four sets with a file %.1f %% in the middle against %.1f %% of the files of the sets, %+.1f: "
              "%s; the threshold is -%.1f in both)" % (
                  "five skills add up as files" if kept and found else
                  "five skills do not add up as files: " + ("the route does not find the skill and pays with the home"
                                                            if not kept and not found else
                                                            "the route pays with the home" if not kept else
                                                            "the route does not find the skill"),
                  em["home"]["route"], em["home"]["words"], loss, "the home is kept" if kept else "the home pays",
                  middle("route", OWN), middle("known", OWN), gap,
                  "the route finds the skill" if found else "the route does not find the skill", PAYS))
        loss_m = em["home"]["margin"] - em["home"]["words"]
        gap_m = middle("margin", OWN) - middle("known", OWN)
        kept_m, found_m = loss_m > -PAYS, gap_m > -PAYS
        print("  M: %s (the margin chosen on the dev parts is %.1f; at home %.1f %% against %.1f %% of words alone, "
              "%+.1f: %s; on the four sets with a file %.1f %% in the middle against %.1f %%, %+.1f: %s; the threshold "
              "is -%.1f in both; the share of the home questions that stay with the home file: %.1f %%, was %.1f %%)"
              % ("no margin was chosen: the rule R stands" if margin == 0 else
                 "with the margin of the home five skills add up as files" if kept_m and found_m else
                 "with the margin of the home five skills do not add up as files: " + (
                     "the home pays and the skill is not found" if not kept_m and not found_m else
                     "the home pays" if not kept_m else "the skill is not found"),
                 margin, em["home"]["margin"], em["home"]["words"], loss_m,
                 "the home is kept" if kept_m else "the home pays", middle("margin", OWN), middle("known", OWN), gap_m,
                 "the skill is found" if found_m else "the skill is not found", PAYS,
                 100 * float((held["home"] == 0).mean()), 100 * float((pick["home"] == 0).mean())))
        wrong_own, wrong_got, each = [], [], []
        for i, k in enumerate(KINDS):
            m = pick[k] != i
            wrong_own.append(got[k][READER[k]][m, 0])
            wrong_got.append(got[k]["route"][m, 0])
            each.append("%s %d of %d (its own file %.1f %%, the file it went to %.1f %%)" % (
                NAME[k], int(m.sum()), len(m), pct(wrong_own[-1]) if m.any() else float("nan"),
                pct(wrong_got[-1]) if m.any() else float("nan")))
        a, b = np.concatenate(wrong_own), np.concatenate(wrong_got)
        cost = pct(a) - pct(b) if len(a) else float("nan")
        print("  C: %s (the questions of the five kinds with a file that the route gave to another file: %d; their own "
              "file answers %.1f %% of them, the file they went to %.1f %%: a wrong turn costs %.1f points; %.1f and "
              "less -- cheap, %.1f and more -- dear; at least %d questions; %s)" % (
                  "too few questions went to another file, the rule is not read" if len(a) < ENOUGH else
                  "a wrong turn of the route is cheap" if cost <= CHEAP else
                  "a wrong turn of the route is dear" if cost >= DEAR else "a wrong turn of the route costs a part",
                  len(a), pct(a) if len(a) else float("nan"), pct(b) if len(a) else float("nan"), cost, CHEAP, DEAR,
                  ENOUGH, "; ".join(each)))
        harm = middle("route", NONE) - middle("words", NONE)
        print("  U: %s (DROP and BioASQ: the device with the route answers %.1f %% in the middle against %.1f %% of "
              "words alone, %+.1f; the threshold is -%.1f)" % (
                  "the files do not harm the kinds with no file" if harm > -HARMS else
                  "the files harm the kinds with no file", middle("route", NONE), middle("words", NONE), harm, HARMS))

    # for reading
    print()
    print("  for reading: what a file gives on its own set over words: %s; what it keeps of the home (words %.1f %%): "
          "%s" % (", ".join("%s %+.1f (%.1f %% against %.1f %%)" % (
              NAME[s], em[s][READER[s]] - em[s]["words"], em[s][READER[s]], em[s]["words"]) for s in OWN),
                  em["home"]["words"], ", ".join("%s %.1f %%" % (w, em["home"][w]) for w in readers[1:])))
    print("  for reading: the share of the questions of a kind that goes to its own file: %s; with signatures of %d "
          "questions: %s" % (
              ", ".join("%s %.1f %%" % (NAME[k], 100 * float((pick[k] == i).mean())) for i, k in enumerate(KINDS)),
              SMALL,
              ", ".join("%s %.1f %%" % (NAME[k], 100 * float((few[k] == i).mean())) for i, k in enumerate(KINDS))))
    print("  for reading: the device with signatures of %d questions: at home %.1f %%, the four sets with a file "
          "%.1f %%, the six sets %.1f %% (signatures of %d: %.1f, %.1f, %.1f)" % (
              SMALL, em["home"]["route-256"], middle("route-256", OWN), middle("route-256", SIX), SIGN,
              em["home"]["route"], middle("route", OWN), middle("route", SIX)))
    print("  for reading: the device: at home %.1f %%, the six sets %.1f %% in the middle, it keeps %.2f of its home "
          "number (with the margin: %.1f, %.1f, %.2f; when the kind is known: %.1f, %.1f, %.2f; words alone: %.1f, "
          "%.1f, %.2f; with the three files of stage 217 only -- words, nq, hotpot: %.1f, %.1f, %.2f; were the best "
          "of the five files taken for every question: %.1f, %.1f)" % (
              tuple(v for w in ("route", "margin", "known", "words", "route-3") for v in (
                  em["home"][w], middle(w, SIX), middle(w, SIX) / em["home"][w]))
              + (em["home"]["any"], middle("any", SIX))))
    print("  for reading: with the margin, the share of the questions of a kind that goes to its own file: %s; the "
          "two sets with no file: %.1f %% in the middle (no margin %.1f %%, words alone %.1f %%)" % (
              ", ".join("%s %.1f %%" % (NAME[k], 100 * float((held[k] == i).mean())) for i, k in enumerate(KINDS)),
              middle("margin", NONE), middle("route", NONE), middle("words", NONE)))
    five = ("re", "nq", "drop", "hotpot", "bio")
    print("  for reading: the five sets of stage 188 in the middle: the device %.1f %%, when the kind is known %.1f "
          "%%, words alone %.1f %% (over the cell in stage 217, three files: 29.5, 30.3, 24.2; the one school of "
          "several sets 30.2)" % (middle("route", five), middle("known", five), middle("words", five)))
    print("  for reading: F1 with the route: %s" % ", ".join(
        "%s %.1f (words %.1f, known %.1f)" % (NAME[c], f1[c]["route"], f1[c]["words"], f1[c]["known"]) for c in SETS))

    def split(a, b):
        only, lost = int((a * (1 - b)).sum()), int(((1 - a) * b).sum())
        return "both right %d, only the first %d, only the second %d (such a split by chance: %.3f)" % (
            int((a * b).sum()), only, lost, chance(only, lost))

    print("  for reading: the pairs of answers, the route against words at home: %s" % split(
        got["home"]["route"][:, 0], got["home"]["words"][:, 0]))
    every = {w: np.concatenate([got[c][w][:, 0] for c in SETS]) for w in ("route", "known", "words")}
    print("  for reading: the pairs of answers, all the %d questions, the route against the known kind: %s" % (
        len(every["route"]), split(every["route"], every["known"])))
    print("  for reading: the pairs of answers, all the questions, the route against words alone: %s" % split(
        every["route"], every["words"]))
    print("  for reading: where the questions of a set go, %:")
    print("    %-22s %s" % ("", " ".join("%8s" % k for k in KINDS)))
    for c in SETS:
        print("    %-22s %s" % (NAME[c] + ":", " ".join(
            "%8.1f" % (100 * float((pick[c] == i).mean()) if len(pick[c]) else float("nan"))
            for i in range(len(KINDS)))))
    _, top, order, _ = law.split(":")
    full = [int((np.bincount(grams.take(int(top), int(order), school[k][:SIGN])[0], minlength=W.BUCKETS) > 0).sum())
            for k in KINDS]
    print("  the files: five readers of 340 722 weights (1.37 MB each) and five signatures of %d counters (%s of them "
          "are not empty: %s); no net under them" % (W.BUCKETS, ", ".join(str(v) for v in full), ", ".join(KINDS)))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("describe")
    d.add_argument("--out", required=True)
    d.add_argument("--squad", required=True)
    d.add_argument("--train", required=True, help="the folder with the training sets of MRQA")
    d.add_argument("--mrqa", required=True, help="the folder with the development sets of MRQA")
    d.add_argument("--probes-re", required=True)
    d.add_argument("--probes-news", required=True)
    d.add_argument("--counts", default=os.path.join(R, "stage146/data/word-counts.npz"))
    c = sub.add_parser("decide")
    c.add_argument("--questions", required=True)
    c.add_argument("--part", required=True, choices=("dev", "test"))
    c.add_argument("--law", default=os.path.join(R, "stage217/law.json"))
    c.add_argument("--answers", default="")
    c.add_argument("--gold-news", default="")
    c.add_argument("--margin", default="", help="dev: the chosen margin is written here; test: it is read from here")
    c.add_argument("--was", default=os.path.join(R, "stage217/data/questions.npz"))
    c.add_argument("--trial", action="store_true")
    c.add_argument("--route-only", action="store_true")
    args = ap.parse_args()
    if args.cmd == "describe":
        return describe(args)
    decide(args)


if __name__ == "__main__":
    main()
