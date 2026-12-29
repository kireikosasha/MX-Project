"""Stage 219: a file of skill that does not forget the home.

Stage 218: the device with no net holds five files -- words (the home) and words taught further on the questions of
one other set, four times.  A file taught on one kind only forgets a part of the home, so a question the route gives
to a wrong file is read by a reader that has unlearned it.  Here every file of a kind goes to the same school with a
rehearsal: the questions of its kind and, mixed with them, the first REPLAY questions of the home school (the
questions the signature of the home is counted from).  The route, the signatures and the questions asked are those
of stage 218; nothing is chosen here.

    python -I decide219.py --questions questions.npz --part dev|test --answers FOLDER --plain FOLDER
                           --gold-news gold-3.json [--trial]

--answers: the answers of the four files with the rehearsal (nq, hotpot, news, re . alone, o1, o2, o3 .jsonl);
--plain: the answers of stage 218 (words and its four plain files).  --part test reads the rules K, H, R, C, U of
README; --trial: only the questions every reader has answered, no rule.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.environ.get("MX_RESULTS") or os.path.join(HERE, "..")
for _d in ("stage217", "stage218"):
    sys.path.insert(0, os.path.join(R, _d))
import route217 as W  # noqa: E402  (it puts stages 188 and 208 on the path)
import route218 as V  # noqa: E402
from decide188 import chance, pct, rows, scores_of  # noqa: E402

KINDS, READER, SETS, NAME, OWN, NONE, SIX = V.KINDS, V.READER, V.SETS, V.NAME, V.OWN, V.NONE, V.SIX
SIGN = V.SIGN
REPLAY = 3000
COSTS = 1.5                 # K: what the rehearsal may take of the skill
FORGETS = 2.0               # H: what a file may forget of the home
PAYS = V.PAYS               # R: as in stages 217 and 218
CHEAP, DEAR, ENOUGH = V.CHEAP, V.DEAR, V.ENOUGH  # C: as in stage 218
HARMS = V.HARMS             # U: as in stage 218


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", required=True)
    ap.add_argument("--part", required=True, choices=("dev", "test"))
    ap.add_argument("--law", default=os.path.join(R, "stage217/law.json"))
    ap.add_argument("--answers", required=True)
    ap.add_argument("--plain", required=True)
    ap.add_argument("--gold-news", required=True)
    ap.add_argument("--trial", action="store_true")
    args = ap.parse_args()
    z = np.load(args.questions)
    kind, role, uuid = z["kind"], z["role"], z["uuid"]
    grams = W.Grams(z)
    with open(args.law) as fh:
        chosen = json.load(fh)
    assert chosen["desc"] == "tokens" and chosen["sign"] == SIGN, chosen
    law = chosen["law"]
    school = {k: np.flatnonzero((kind == k) & (role == "school")) for k in KINDS}
    part = args.part
    idx = {c: np.flatnonzero((kind == c) & (role == part)) for c in SETS}
    pick = {c: grams.route(law, [school[k][:SIGN] for k in KINDS], idx[c]) if len(idx[c]) else
            np.zeros(0, dtype=np.int64) for c in SETS}
    with open(os.path.join(R, "stage175/data/gold.json")) as fh:
        gold = json.load(fh)
    with open(os.path.join(R, "stage188/data/gold.json")) as fh:
        gold.update(json.load(fh))
    with open(args.gold_news) as fh:
        gold.update(json.load(fh))
    files = [READER[k] for k in KINDS]  # words, nq, hotpot, news, re

    def kept(folder, names):
        out = {w: {} for w in names}
        for w in names:
            for t in ("alone", "o1", "o2", "o3"):
                for a in rows(os.path.join(folder, "%s.%s.jsonl" % (w, t))):
                    out[w][a["uuid"]] = a
        return out

    plain = kept(args.plain, files)
    again = kept(args.answers, files[1:])
    again["words"] = plain["words"]  # the home file is the same file
    if args.trial:
        for c in SETS:
            ok = np.array([all(str(u) in plain[w] and str(u) in again[w] for w in files) for u in uuid[idx[c]]],
                          dtype=bool)
            idx[c], pick[c] = idx[c][ok], pick[c][ok]
    em, f1, got = {}, {}, {}
    for c in SETS:
        keys = [str(u) for u in uuid[idx[c]]]
        n = np.arange(len(keys))
        g = {}
        for tag, said in (("plain", plain), ("again", again)):
            m = {w: np.array([scores_of(said[w][u]["answer"], gold[u]) for u in keys]).reshape(-1, 2) for w in files}
            stack = np.stack([m[w] for w in files])
            for w in files:
                g[tag + ":" + w] = m[w]
            g[tag + ":route"] = stack[pick[c], n]
            g[tag + ":known"] = m[READER.get(c, "words")]
            g[tag + ":any"] = stack.max(0)
        got[c] = g
        em[c] = {w: pct(m[:, 0]) if len(m) else float("nan") for w, m in g.items()}
        f1[c] = {w: pct(m[:, 1]) if len(m) else float("nan") for w, m in g.items()}

    def middle(who, shorts, table=em):
        return float(np.mean([table[s][who] for s in shorts]))

    print("Stage 219: a file of skill that does not forget the home -- every file of a kind is taught on the questions "
          "of its kind mixed with the first %d questions of the home school; the route, the signatures and the "
          "questions are those of stage 218 (%s)" % (REPLAY, law))
    print()
    print("  the %s parts, the exact match: words (the home file); then for every file of a kind the plain file of "
          "stage 218 / the file with the rehearsal; route -- the device with the route, known -- the file of the set "
          "when the set is known (words where there is none), plain / with the rehearsal; then what part of the "
          "questions the route gives to every file" % part)
    print("    %-22s %5s  %7s  %s  %13s  %13s    %s" % (
        "", "", "words", "  ".join("%13s" % w for w in files[1:]), "route", "known", "  ".join("%7s" % w for w in files)))

    def two(c, w):
        return "%6.1f/%6.1f" % (em[c]["plain:" + w], em[c]["again:" + w])

    for c in SETS:
        print("    %-22s %5d  %7.1f  %s  %s  %s    %s" % (
            NAME[c] + ":", len(idx[c]), em[c]["plain:words"], "  ".join(two(c, w) for w in files[1:]),
            two(c, "route"), two(c, "known"),
            "  ".join("%6.0f%%" % (100 * float((pick[c] == i).mean()) if len(pick[c]) else float("nan"))
                      for i in range(len(KINDS)))))
    for label, shorts in (("four sets with a file", OWN), ("two sets with no file", NONE), ("the six sets", SIX)):
        print("    %-22s %5s  %7.1f  %s  %s  %s" % (
            label + ":", "", middle("plain:words", shorts),
            "  ".join("%6.1f/%6.1f" % (middle("plain:" + w, shorts), middle("again:" + w, shorts)) for w in files[1:]),
            "%6.1f/%6.1f" % (middle("plain:route", shorts), middle("again:route", shorts)),
            "%6.1f/%6.1f" % (middle("plain:known", shorts), middle("again:known", shorts))))
    print()
    home = em["home"]["plain:words"]
    if part == "dev" or args.trial:
        print("  %s: no rule is read" % ("a trial" if args.trial else "the dev parts"))
    else:
        skill = {s: em[s]["again:" + READER[s]] - em[s]["plain:" + READER[s]] for s in OWN}
        took = float(np.mean(list(skill.values())))
        print("  K: %s (the file with the rehearsal against the plain file on its own set: %s; %+.1f in the middle; "
              "the threshold is -%.1f)" % (
                  "the rehearsal of the home does not cost the skill" if took > -COSTS else
                  "the rehearsal of the home costs the skill",
                  ", ".join("%s %+.1f (%.1f %% against %.1f %%)" % (
                      NAME[s], skill[s], em[s]["again:" + READER[s]], em[s]["plain:" + READER[s]]) for s in OWN),
                  took, COSTS))
        forgot = float(np.mean([em["home"]["again:" + w] for w in files[1:]])) - home
        forgot_plain = float(np.mean([em["home"]["plain:" + w] for w in files[1:]])) - home
        print("  H: %s (at home the four files with the rehearsal answer %s, %.1f %% in the middle against %.1f %% of "
              "words: %+.1f; the plain files: %s, %+.1f; the threshold is -%.1f)" % (
                  "a file with the rehearsal does not forget the home" if forgot > -FORGETS else
                  "a file with the rehearsal forgets the home",
                  ", ".join("%s %.1f %%" % (w, em["home"]["again:" + w]) for w in files[1:]), forgot + home, home, forgot,
                  ", ".join("%s %.1f %%" % (w, em["home"]["plain:" + w]) for w in files[1:]), forgot_plain, FORGETS))
        loss = em["home"]["again:route"] - home
        gap = middle("again:route", OWN) - middle("plain:known", OWN)
        keeps, finds = loss > -PAYS, gap > -PAYS
        print("  R: %s (at home the device answers %.1f %% against %.1f %% of words alone, %+.1f: %s; on the four sets "
              "with a file %.1f %% in the middle against %.1f %% of the plain files of the sets, %+.1f: %s; the "
              "threshold is -%.1f in both; with the plain files the device gave %.1f %% at home, %+.1f, and %.1f %% "
              "on the four sets, %+.1f)" % (
                  "with the rehearsal five skills add up as files" if keeps and finds else
                  "with the rehearsal five skills do not add up as files: " + (
                      "the home pays and the skill is lost" if not keeps and not finds else
                      "the home pays" if not keeps else "the skill is lost"),
                  em["home"]["again:route"], home, loss, "the home is kept" if keeps else "the home pays",
                  middle("again:route", OWN), middle("plain:known", OWN), gap,
                  "the skill is kept" if finds else "the skill is lost", PAYS,
                  em["home"]["plain:route"], em["home"]["plain:route"] - home, middle("plain:route", OWN),
                  middle("plain:route", OWN) - middle("plain:known", OWN)))
        line = {}
        for tag in ("again", "plain"):
            own, went, each = [], [], []
            for i, k in enumerate(KINDS):
                m = pick[k] != i
                own.append(got[k][tag + ":" + READER[k]][m, 0])
                went.append(got[k][tag + ":route"][m, 0])
                each.append("%s %d of %d (its own file %.1f %%, the file it went to %.1f %%)" % (
                    NAME[k], int(m.sum()), len(m), pct(own[-1]) if m.any() else float("nan"),
                    pct(went[-1]) if m.any() else float("nan")))
            a, b = np.concatenate(own), np.concatenate(went)
            line[tag] = (len(a), pct(a) if len(a) else float("nan"), pct(b) if len(a) else float("nan"), "; ".join(each))
        n, a, b, each = line["again"]
        cost = a - b
        print("  C: %s (the questions of the five kinds with a file that the route gave to another file: %d; their own "
              "file answers %.1f %% of them, the file they went to %.1f %%: a wrong turn costs %.1f points; with the "
              "plain files it cost %.1f; %.1f and less -- cheap, %.1f and more -- dear; at least %d questions; %s)" % (
                  "too few questions went to another file, the rule is not read" if n < ENOUGH else
                  "with the rehearsal a wrong turn of the route is cheap" if cost <= CHEAP else
                  "with the rehearsal a wrong turn of the route is dear" if cost >= DEAR else
                  "with the rehearsal a wrong turn of the route costs a part",
                  n, a, b, cost, line["plain"][1] - line["plain"][2], CHEAP, DEAR, ENOUGH, each))
        harm = middle("again:route", NONE) - middle("plain:words", NONE)
        print("  U: %s (DROP and BioASQ: the device answers %.1f %% in the middle against %.1f %% of words alone, "
              "%+.1f; with the plain files %.1f %%, %+.1f; the threshold is -%.1f)" % (
                  "the files with the rehearsal do not harm the kinds with no file" if harm > -HARMS else
                  "the files with the rehearsal harm the kinds with no file",
                  middle("again:route", NONE), middle("plain:words", NONE), harm, middle("plain:route", NONE),
                  middle("plain:route", NONE) - middle("plain:words", NONE), HARMS))

    # for reading
    print()
    for tag, label in (("again", "with the rehearsal"), ("plain", "with the plain files")):
        print("  for reading: the device %s: at home %.1f %%, the six sets %.1f %% in the middle, it keeps %.2f of its "
              "home number (when the kind is known: %.1f, %.1f, %.2f; were the best of the five files taken for every "
              "question: %.1f, %.1f)" % (
                  label, em["home"][tag + ":route"], middle(tag + ":route", SIX),
                  middle(tag + ":route", SIX) / em["home"][tag + ":route"], em["home"][tag + ":known"],
                  middle(tag + ":known", SIX), middle(tag + ":known", SIX) / em["home"][tag + ":known"],
                  em["home"][tag + ":any"], middle(tag + ":any", SIX)))
    print("  for reading: words alone: at home %.1f %%, the six sets %.1f %% in the middle, it keeps %.2f" % (
        home, middle("plain:words", SIX), middle("plain:words", SIX) / home))
    five = ("re", "nq", "drop", "hotpot", "bio")
    print("  for reading: the five sets of stage 188 in the middle: the device with the rehearsal %.1f %%, with the "
          "plain files %.1f %%, words alone %.1f %% (over the cell in stage 217, three files: 29.5; the one school of "
          "several sets 30.2)" % (middle("again:route", five), middle("plain:route", five), middle("plain:words", five)))
    print("  for reading: a file on the sets that are not its own, the middle of the other five sets, plain / with "
          "the rehearsal: %s" % ", ".join("%s %.1f / %.1f" % (
              w, float(np.mean([em[s]["plain:" + w] for s in SIX if READER.get(s) != w])),
              float(np.mean([em[s]["again:" + w] for s in SIX if READER.get(s) != w]))) for w in files[1:]))
    print("  for reading: F1 of the device with the rehearsal: %s" % ", ".join(
        "%s %.1f (plain %.1f, words %.1f)" % (NAME[c], f1[c]["again:route"], f1[c]["plain:route"], f1[c]["plain:words"])
        for c in SETS))

    def split(a, b):
        only, lost = int((a * (1 - b)).sum()), int(((1 - a) * b).sum())
        return "both right %d, only the first %d, only the second %d (such a split by chance: %.3f)" % (
            int((a * b).sum()), only, lost, chance(only, lost))

    every = {w: np.concatenate([got[c][w][:, 0] for c in SETS]) for w in (
        "again:route", "plain:route", "plain:words", "plain:known")}
    print("  for reading: the pairs of answers, all the %d questions, the device with the rehearsal against the device "
          "with the plain files: %s" % (len(every["again:route"]), split(every["again:route"], every["plain:route"])))
    print("  for reading: the pairs of answers, all the questions, the device with the rehearsal against the plain "
          "files when the kind is known: %s" % split(every["again:route"], every["plain:known"]))
    print("  for reading: the pairs of answers, at home, the device with the rehearsal against words alone: %s" % split(
        got["home"]["again:route"][:, 0], got["home"]["plain:words"][:, 0]))


if __name__ == "__main__":
    main()
