"""Stage 224: a skill in minutes -- 256 examples for the file and for the signature.

Stages 218 and 222: the device with no net holds five files of a reader (words and words taught further on one set
of questions each: thousands of questions, eight minutes of the processor a file) and a route that counts (the
question and its page against the signatures of the files, 3000 questions of a school each).  Here a skill is made
of the first 256 examples of its school and of nothing else: the file is words taught further on the first 256
answers (tune210.py --take 256: 64 steps), the two signatures are counted from the first 256 questions and from the
pages over them.  The home file is words, its signature is that of stage 222 (3000 questions of its school).  The law
of the counts and the weight of the page are those of stages 217 and 222, as they are.

    python few224.py decide --questions Q.npz --pages pages.npz --law law.json --part dev|test --answers DIR
                            --full DIR --gold-news gold-3.json [--trial]

--answers  the answers of words and of the four files of 256 examples (this stage)
--full     the answers of the five files of stage 218 (the whole schools)
--trial    only the questions the files of this stage have answered (a check of the glue, no rule)
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.environ.get("MX_RESULTS") or os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(R, "stage222"))
import page222 as P  # noqa: E402  (it puts stages 218, 217, 188 on the path)

V, W = P.V, P.W
pct, rows, scores_of = P.pct, P.rows, P.scores_of
KINDS, SETS, READER, NAME, SIGN = P.KINDS, P.SETS, P.READER, P.NAME, P.SIGN
OWN, NONE, SIX = P.OWN, P.NONE, P.SIX
FEW = 256                     # the examples of a skill: for the file and for the signature
LEARNT = 3.0                  # K is read if the whole school gives so many points
HALF, QUARTER = 0.5, 0.25     # K: the part of the gain of the whole school that 256 examples give
HOLDS, FAILS = 2.0, 5.0       # S: points of the share that goes to the own file lost by the short signature
PAYS, HARMS = P.PAYS, P.HARMS  # R: 2.0, U: 1.5 -- as in stages 218, 219 and 222
WIDER, NOT_WIDER = 3.0, 1.0   # H: points on the six sets over words alone
CHEAP, DEAR, ENOUGH = P.CHEAP, P.DEAR, P.ENOUGH


class Few(P.Route):
    """The route of stage 222 with the signatures of the four skills counted from their first examples only."""

    def __init__(self, questions, pages, few):
        super().__init__(questions, pages)
        asked = set(self.page[np.isin(self.role, ("dev", "test"))].tolist())
        self.sign_q = [self.school[k][:SIGN if k == "home" else few] for k in KINDS]
        self.sign_p, self.left = [], {}
        for k, q in zip(KINDS, self.sign_q):
            own = np.unique(self.page[q])
            keep = np.array([p for p in own.tolist() if p not in asked], dtype=np.int64)
            self.sign_p.append(keep)
            self.left[k] = (len(keep), len(own) - len(keep))
        self.logq = self.counts(self.gq, self.sign_q)
        self.logp = self.counts(self.gp, self.sign_p)


def decide(args):
    big, few = P.Route(args.questions, args.pages), Few(args.questions, args.pages, FEW)
    weight, part = P.weight_of(args.law), args.part
    print("Stage 224: a skill in minutes -- words and four files of words taught further on the first %d answers of "
          "one set each, under the route that sees the page (stage 222, the weight of the page %s) with the "
          "signatures of the four skills counted from the first %d questions of their schools and the pages over "
          "them; next to them the files and the signatures of the whole schools (stages 218 and 222)" % (
              FEW, P.name_of(weight), FEW))
    print("  the law of the counts is the law of stage 217 (%s); the home signature: %d questions and %d pages; the "
          "signatures of the skills: %s (pages left out because they stand under a question of the dev or test "
          "parts: %s)" % (few.law, len(few.sign_q[0]), few.left["home"][0], ", ".join(
              "%s %d questions and %d pages" % (k, len(q), few.left[k][0]) for k, q in zip(KINDS[1:], few.sign_q[1:])),
              ", ".join("%s %d" % (k, few.left[k][1]) for k in KINDS)))
    readers = [READER[k] for k in KINDS]

    def said_of(folder):
        said = {w: {} for w in readers}
        for w in readers:
            for t in ("alone", "o1", "o2", "o3"):
                for a in rows(os.path.join(folder, "%s.%s.jsonl" % (w, t))):
                    said[w][a["uuid"]] = a["answer"]
        return said

    small_said, full_said = said_of(args.answers), said_of(args.full)
    idx = {c: few.at(c, part) for c in SETS}
    if args.trial:  # only the questions every file of this stage has answered
        have = set.intersection(*(set(small_said[w]) for w in readers))
        idx = {c: np.array([i for i in idx[c] if str(few.uuid[i]) in have], dtype=np.int64) for c in SETS}
        print("  a trial: %s questions are answered by every file" % ", ".join(
            "%s %d" % (c, len(idx[c])) for c in SETS))
    with open(os.path.join(R, "stage175/data/gold.json")) as fh:
        gold = json.load(fh)
    with open(os.path.join(R, "stage188/data/gold.json")) as fh:
        gold.update(json.load(fh))
    with open(args.gold_news) as fh:
        gold.update(json.load(fh))

    def marks_of(said):
        return {c: np.stack([np.array([scores_of(said[w][str(u)], gold[str(u)]) for u in few.uuid[idx[c]]]).reshape(
            -1, 2) for w in readers]) for c in SETS}

    small, full = marks_of(small_said), marks_of(full_said)
    same = sum(small_said["words"][u] == full_said["words"][u] for u in small_said["words"])
    print("  words answers here as in stage 218 at %d of %d questions" % (same, len(small_said["words"])))
    assert same >= 0.995 * len(small_said["words"]), "words does not answer as in stage 218"
    to_big = {c: big.route(idx[c], weight) for c in SETS}  # the signatures of the whole schools (stage 222)
    to_few = {c: few.route(idx[c], weight) for c in SETS}  # the signatures of 256 questions

    def got(marks, c, pick):
        return marks[c][pick, np.arange(len(pick))]

    def known(marks, c):
        return marks[c][KINDS.index(c) if c in KINDS else 0]

    em = {}
    for c in SETS:
        em[c] = dict(words=pct(small[c][0][:, 0]), full=pct(known(full, c)[:, 0]), few=pct(known(small, c)[:, 0]),
                     dfull=pct(got(full, c, to_big[c])[:, 0]), dfew=pct(got(small, c, to_few[c])[:, 0]),
                     dmix=pct(got(small, c, to_big[c])[:, 0]), any=pct(small[c].max(0)[:, 0]))
    mid = lambda who, shorts: float(np.mean([em[s][who] for s in shorts]))  # noqa: E731
    cols = ("words", "full", "few", "dfull", "dfew", "dmix")
    print()
    print("  the %s parts, the exact match: words alone; the file of the set when the set is known -- of the whole "
          "school (stage 218) and of %d examples; the device of stage 222 (the files and the signatures of the "
          "whole schools); the device of this stage (the files and the signatures of %d examples); the files of %d "
          "examples under the signatures of the whole schools; then the share of the questions that goes to the "
          "file of the set (to the home file where the set has none): the signatures of the whole schools -> of %d "
          "questions" % (part, FEW, FEW, FEW, FEW))
    print("    %-22s %5s  %s    %s" % ("", "", "  ".join("%10s" % w for w in (
        "words", "known-all", "known-256", "device-all", "device-256", "256/sign-all")), "own file"))
    share = {}
    for c in SETS:
        own = KINDS.index(c) if c in KINDS else 0
        share[c] = tuple(100.0 * float((p[c] == own).mean()) if len(p[c]) else float("nan") for p in (to_big, to_few))
        print("    %-22s %5d  %s    %5.1f%% -> %5.1f%%" % (NAME[c] + ":", len(idx[c]), "  ".join(
            "%10.1f" % em[c][w] for w in cols), share[c][0], share[c][1]))
    for label, shorts in (("four sets with a file", OWN), ("two sets with no file", NONE), ("the six sets", SIX)):
        print("    %-22s %5s  %s" % (label + ":", "", "  ".join("%10.1f" % mid(w, shorts) for w in cols)))
    print()
    print("  where the questions of a set go with the signatures of %d questions, %%:" % FEW)
    print("    %-22s %s" % ("", "  ".join("%7s" % k for k in KINDS)))
    for c in SETS:
        print("    %-22s %s" % (NAME[c] + ":", "  ".join(
            "%7.1f" % (100.0 * float((to_few[c] == i).mean())) for i in range(len(KINDS)))))
    print()
    if part == "dev" or args.trial:
        print("  %s: no rule is read" % ("a trial" if args.trial else "the dev parts"))
        return
    g_few = {c: em[c]["few"] - em[c]["words"] for c in OWN}
    g_all = {c: em[c]["full"] - em[c]["words"] for c in OWN}
    m_few, m_all = float(np.mean(list(g_few.values()))), float(np.mean(list(g_all.values())))
    ratio = m_few / m_all if m_all > 0 else float("nan")
    print("  K: %s (what the file of a set gives over words on its set, the middle of the four sets: %+.1f with %d "
          "examples against %+.1f with the whole school -- %.2f of it; %s; %.2f and more -- learnt from hundreds, "
          "%.2f and less -- not learnt)" % (
              "the whole school gives less than %.1f: the rule is not read" % LEARNT if m_all < LEARNT
              else "a kind of questions is learnt from hundreds of examples with no net" if ratio >= HALF
              else "a kind of questions is not learnt from hundreds of examples" if ratio <= QUARTER
              else "a kind of questions is learnt from hundreds of examples in part",
              m_few, FEW, m_all, ratio, ", ".join("%s %+.1f of %+.1f (%.2f)" % (
                  NAME[c], g_few[c], g_all[c], g_few[c] / g_all[c] if g_all[c] > 0 else float("nan")) for c in OWN),
              HALF, QUARTER))
    s_big, s_few = (float(np.mean([share[k][i] for k in KINDS])) for i in (0, 1))
    print("  S: %d questions and their pages %s for a signature (the share of the questions that goes to the file of "
          "its kind, the middle of the five kinds: %.1f %% against %.1f %% with the signatures of the whole "
          "schools, %+.1f; %s; -%.1f and above -- enough, -%.1f and below -- not enough)" % (
              FEW, "are enough" if s_few - s_big >= -HOLDS else "are not enough" if s_few - s_big <= -FAILS
              else "are almost enough", s_few, s_big, s_few - s_big,
              ", ".join("%s %.1f -> %.1f" % (NAME[k], share[k][0], share[k][1]) for k in KINDS), HOLDS, FAILS))
    home, skill = em["home"]["dfew"] - em["home"]["words"], mid("dfew", OWN) - mid("few", OWN)
    kept, found = home > -PAYS, skill > -PAYS
    print("  R: the skills of %d examples %s (at home the device answers %.1f %% against %.1f %% of words alone, "
          "%+.1f: the home %s; on the four sets with a file %.1f %% in the middle against %.1f %% of the files of "
          "the sets, %+.1f: the skill %s; the threshold is -%.1f in both)" % (
              FEW, "add up as files" if kept and found else "do not add up as files: %s" % (
                  "the home pays and the skill is not found" if not kept and not found
                  else "the home pays" if not kept else "the skill is not found"),
              em["home"]["dfew"], em["home"]["words"], home, "is kept" if kept else "pays",
              mid("dfew", OWN), mid("few", OWN), skill, "is found" if found else "is not found", PAYS))
    none = mid("dfew", NONE) - mid("words", NONE)
    print("  U: the files of %d examples %s the kinds with no file (DROP and BioASQ: the device answers %.1f %% in "
          "the middle against %.1f %% of words alone, %+.1f; the threshold is -%.1f)" % (
              FEW, "do not harm" if none > -HARMS else "harm", mid("dfew", NONE), mid("words", NONE), none, HARMS))
    wide, wide_all = mid("dfew", SIX) - mid("words", SIX), mid("dfull", SIX) - mid("words", SIX)
    print("  H: skills made in minutes %s (the six sets in the middle: the device %.1f %% against %.1f %% of words "
          "alone, %+.1f; with the whole schools %.1f %%, %+.1f: %d examples a skill give %.2f of it; %.1f and more "
          "-- wider, %.1f and less -- not)" % (
              "make the device wider" if wide >= WIDER else "do not make the device wider" if wide <= NOT_WIDER
              else "make the device a little wider", mid("dfew", SIX), mid("words", SIX), wide, mid("dfull", SIX),
              wide_all, FEW, wide / wide_all if wide_all > 0 else float("nan"), WIDER, NOT_WIDER))
    print()

    def cost(marks, pick):
        own, went, n = [], [], 0
        for i, k in enumerate(KINDS):
            off = pick[k] != i
            own.append(marks[k][i][off, 0])
            went.append(got(marks, k, pick[k])[off, 0])
            n += int(off.sum())
        own, went = np.concatenate(own), np.concatenate(went)
        return n, pct(own), pct(went)

    n1, a1, b1 = cost(small, to_few)
    n0, a0, b0 = cost(full, to_big)
    print("  for reading: a wrong turn of the route: %s (the questions of the five kinds with a file that went to "
          "another file: %d; their own file answers %.1f %% of them, the file they went to %.1f %%: %.1f points; "
          "with the files and the signatures of the whole schools: %d questions, %.1f %% and %.1f %%, %.1f points; "
          "%.1f and less -- cheap, %.1f and more -- dear; at least %d questions)" % (
              "too few to say" if n1 < ENOUGH else "cheap" if a1 - b1 <= CHEAP else "dear" if a1 - b1 >= DEAR
              else "costs a part", n1, a1, b1, a1 - b1, n0, a0, b0, a0 - b0, CHEAP, DEAR, ENOUGH))
    print("  for reading: what a file forgets at home (the exact match at home, to the %.1f %% of words): %s; the "
          "files of the whole schools: %s" % (em["home"]["words"], ", ".join("%s %.1f (%+.1f)" % (
              k, pct(small["home"][i][:, 0]), pct(small["home"][i][:, 0]) - em["home"]["words"])
              for i, k in enumerate(KINDS) if i), ", ".join("%s %.1f (%+.1f)" % (
                  k, pct(full["home"][i][:, 0]), pct(full["home"][i][:, 0]) - em["home"]["words"])
                  for i, k in enumerate(KINDS) if i)))
    keeps = lambda who: mid(who, SIX) / em["home"][who]  # noqa: E731
    print("  for reading: the device of this stage: at home %.1f %%, the six sets %.1f %% in the middle, it keeps "
          "%.2f of its home number (the device of the whole schools: %.1f, %.1f, %.2f; words alone: %.1f, %.1f, "
          "%.2f; when the kind is known, the files of %d examples: %.1f, %.1f; were the best of the five files "
          "taken for every question: %.1f, %.1f)" % (
              em["home"]["dfew"], mid("dfew", SIX), keeps("dfew"), em["home"]["dfull"], mid("dfull", SIX),
              keeps("dfull"), em["home"]["words"], mid("words", SIX), keeps("words"), FEW, em["home"]["few"],
              mid("few", SIX), em["home"]["any"], mid("any", SIX)))
    print("  for reading: the files of %d examples under the signatures of the whole schools: at home %.1f %%, the "
          "four sets with a file %.1f %%, the two sets with no file %.1f %%, the six sets %.1f %%" % (
              FEW, em["home"]["dmix"], mid("dmix", OWN), mid("dmix", NONE), mid("dmix", SIX)))
    five188 = [s for s in SIX if s != "news"]
    print("  for reading: the five sets of stage 188 in the middle: the device of this stage %.1f %%, the device of "
          "the whole schools %.1f %%, the files of %d examples when the kind is known %.1f %%, words alone %.1f %%"
          % (mid("dfew", five188), mid("dfull", five188), FEW, mid("few", five188), mid("words", five188)))

    def f1(marks, pick, shorts):
        return float(np.mean([pct(got(marks, c, pick[c])[:, 1]) for c in shorts]))

    print("  for reading: F1: the device of this stage: at home %.1f %%, the six sets %.1f %%; the device of the "
          "whole schools: %.1f %%, %.1f %%; words alone: %.1f %%, %.1f %%" % (
              f1(small, to_few, ["home"]), f1(small, to_few, SIX), f1(full, to_big, ["home"]), f1(full, to_big, SIX),
              pct(small["home"][0][:, 1]), float(np.mean([pct(small[c][0][:, 1]) for c in SIX]))))

    def split(a, b):
        only, lost = int((a * (1 - b)).sum()), int(((1 - a) * b).sum())
        return "both right %d, only the first %d, only the second %d (such a split by chance: %.3f)" % (
            int((a * b).sum()), only, lost, V.chance(only, lost))

    cat = lambda marks, pick: np.concatenate([got(marks, c, pick[c])[:, 0] for c in SETS])  # noqa: E731
    total = sum(len(idx[c]) for c in SETS)
    print("  for reading: the pairs of answers, all the %d questions, the device of this stage against words alone: "
          "%s" % (total, split(cat(small, to_few), np.concatenate([small[c][0][:, 0] for c in SETS]))))
    print("  for reading: the pairs of answers, all the questions, the device of this stage against the device of "
          "the whole schools: %s" % split(cat(small, to_few), cat(full, to_big)))
    print("  for reading: the pairs of answers, at home, the device of this stage against words alone: %s" % split(
        got(small, "home", to_few["home"])[:, 0], small["home"][0][:, 0]))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("decide")
    c.add_argument("--questions", required=True)
    c.add_argument("--pages", required=True)
    c.add_argument("--law", required=True)
    c.add_argument("--part", required=True, choices=("dev", "test"))
    c.add_argument("--answers", required=True, help="the answers of words and of the four files of this stage")
    c.add_argument("--full", required=True, help="the answers of the five files of stage 218")
    c.add_argument("--gold-news", required=True)
    c.add_argument("--trial", action="store_true")
    args = ap.parse_args()
    {"decide": decide}[args.cmd](args)


if __name__ == "__main__":
    main()
