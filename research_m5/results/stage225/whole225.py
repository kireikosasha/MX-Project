"""Stage 225: the whole device over the cell of words.

Stage 216: a cell of words taught on 356 MB of text (cell.pt of the rung 256:356:1, 889 080 weights) reads the page
beside the counted dictionary, and the reader over it (reader.pt, 340 722 weights, taught on the questions of SQuAD)
answers more often at home than the reader over no net (words).  Stages 218, 222 and 224: over no net the device
holds five files of a reader -- words and words taught further on one set of questions each (the whole school, or
its first 256 answers) -- and a route that counts (the question and its page against the signatures of the files).
Here the same files are made over the cell: the reader of stage 216 is taught further on one set each, twice (the
whole school; the first 256 answers), and the files answer under the same routes.  The routes do not look at a
reader: the signatures are those of stages 222 (3000 questions of a school) and 224 (256 questions), as they are.

    python whole225.py decide --questions Q.npz --pages pages.npz --law law.json --part dev|test --answers DIR
                              --none-all DIR --none-few DIR --gold-news gold-3.json
                              [--gpt-home F --gpt-other F F] [--trial]

--answers   the answers of the readers of this stage: cell (the reader of stage 216), nq, hotpot, news, re (the
            whole schools), nq-few, hotpot-few, news-few, re-few (the first 256 answers)
--none-all  the answers of the five files of stage 218 (no net, the whole schools)
--none-few  the answers of the five files of stage 224 (no net, 256 examples)
--gpt-home, --gpt-other  the answers of GPT-2 small taught on SQuAD whole (stages 176 and 188), for the rule E
--trial     only the questions every reader of this stage has answered (a check of the glue, no rule)
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.environ.get("MX_RESULTS") or os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(R, "stage224"))
import few224 as F  # noqa: E402  (it puts stage 222 on the path, and that one stages 218, 217, 188)

P = F.P
V = P.V
pct, rows, scores_of = P.pct, P.rows, P.scores_of
KINDS, SETS, READER, NAME = P.KINDS, P.SETS, P.READER, P.NAME
OWN, NONE, SIX = P.OWN, P.NONE, P.SIX
FEW = F.FEW                       # 256
REACH, NOT_REACH = 3.0, 1.0       # A: points at home the device over the cell has over the device with no net
LIFTS, NOT_LIFTS = 2.0, 0.0       # N: the same on the four sets with a file
PAYS, HARMS = P.PAYS, P.HARMS     # R: 2.0, U: 1.5 -- as in stages 218, 219, 222 and 224
LEARNT, HALF, QUARTER = F.LEARNT, F.HALF, F.QUARTER  # K: as in stage 224
MORE = 3.0                        # E: points over or under the model taught whole
WIDER, NOT_WIDER = F.WIDER, F.NOT_WIDER  # H: as in stage 224
CHEAP, DEAR, ENOUGH = P.CHEAP, P.DEAR, P.ENOUGH
CELL = "cell"                     # the reader of stage 216, the home file of the device over the cell
CELL_WEIGHTS, READER_WEIGHTS, GPT_WEIGHTS = 889080, 340722, 124439808
TEXTS = ("alone", "o1", "o2", "o3")


def said_of(folder, names):
    said = {w: {} for w in names}
    for w in names:
        for t in TEXTS:
            for a in rows(os.path.join(folder, "%s.%s.jsonl" % (w, t))):
                said[w][a["uuid"]] = a["answer"]
    return said


def decide(args):
    big, few = P.Route(args.questions, args.pages), F.Few(args.questions, args.pages, FEW)
    weight, part = P.weight_of(args.law), args.part
    print("Stage 225: the whole device over the cell of words -- the reader of stage 216 (over the cell of %d "
          "weights) and four files of it taught further on one set each (the whole school; the first %d answers), "
          "under the routes that see the page (the weight of the page %s): the signatures of the whole schools "
          "(stage 222) for the files of the whole schools, the signatures of %d questions (stage 224) for the "
          "files of %d examples; next to them the device with no net (stages 218, 222, 224)" % (
              CELL_WEIGHTS, FEW, P.name_of(weight), FEW, FEW))
    none = [READER[k] for k in KINDS]
    call = [CELL] + list(KINDS[1:])
    cfew = [CELL] + ["%s-few" % k for k in KINDS[1:]]
    said = dict(nall=said_of(args.none_all, none), nfew=said_of(args.none_few, none),
                call=said_of(args.answers, call), cfew=said_of(args.answers, cfew))
    names = dict(nall=none, nfew=none, call=call, cfew=cfew)
    idx = {c: few.at(c, part) for c in SETS}
    if args.trial:  # only the questions every reader of this stage has answered
        have = set.intersection(*(set(said[f][w]) for f in ("call", "cfew") for w in names[f]))
        idx = {c: np.array([i for i in idx[c] if str(few.uuid[i]) in have], dtype=np.int64) for c in SETS}
        print("  a trial: %s questions are answered by every reader" % ", ".join(
            "%s %d" % (c, len(idx[c])) for c in SETS))
    with open(os.path.join(R, "stage175/data/gold.json")) as fh:
        gold = json.load(fh)
    with open(os.path.join(R, "stage188/data/gold.json")) as fh:
        gold.update(json.load(fh))
    with open(args.gold_news) as fh:
        gold.update(json.load(fh))

    def score(answers, c):
        return np.array([scores_of(answers[str(u)], gold[str(u)]) for u in few.uuid[idx[c]]]).reshape(-1, 2)

    marks = {f: {c: np.stack([score(said[f][w], c) for w in names[f]]) for c in SETS} for f in said}
    same = sum(said["nall"]["words"][u] == said["nfew"]["words"][u] for u in said["nfew"]["words"])
    print("  words (no net) answers in stage 224 as in stage 218 at %d of %d questions" % (
        same, len(said["nfew"]["words"])))
    assert same >= 0.995 * len(said["nfew"]["words"]), "words does not answer as in stage 218"
    pick = dict(nall={c: big.route(idx[c], weight) for c in SETS}, nfew={c: few.route(idx[c], weight) for c in SETS})
    pick["call"], pick["cfew"] = pick["nall"], pick["nfew"]

    def got(f, c):  # the device: every question goes where the route sends it
        return marks[f][c][pick[f][c], np.arange(len(idx[c]))]

    def known(f, c):  # the file of the set when the set is known (the home file where the set has none)
        return marks[f][c][KINDS.index(c) if c in KINDS else 0]

    em = {}
    for c in SETS:
        em[c] = dict(words=pct(marks["nall"][c][0][:, 0]), nd_all=pct(got("nall", c)[:, 0]),
                     nd_few=pct(got("nfew", c)[:, 0]), nk_all=pct(known("nall", c)[:, 0]),
                     nk_few=pct(known("nfew", c)[:, 0]), cell=pct(marks["call"][c][0][:, 0]),
                     ck_all=pct(known("call", c)[:, 0]), ck_few=pct(known("cfew", c)[:, 0]),
                     cd_all=pct(got("call", c)[:, 0]), cd_few=pct(got("cfew", c)[:, 0]),
                     any=pct(marks["call"][c].max(0)[:, 0]))
    mid = lambda who, shorts: float(np.mean([em[s][who] for s in shorts]))  # noqa: E731
    cols = ("words", "nd_all", "nd_few", "cell", "ck_all", "ck_few", "cd_all", "cd_few")
    print()
    print("  the %s parts, the exact match.  No net: words alone; the device of stage 222 (the files and the "
          "signatures of the whole schools); the device of stage 224 (%d examples).  Over the cell: the reader of "
          "stage 216 alone; the file of the set when the set is known -- of the whole school and of %d examples; "
          "the device of the whole schools; the device of %d examples" % (part, FEW, FEW, FEW))
    print("    %-22s %5s  %s" % ("", "", "  ".join("%10s" % w for w in (
        "words", "none-all", "none-256", "cell", "known-all", "known-256", "device-all", "device-256"))))
    for c in SETS:
        print("    %-22s %5d  %s" % (NAME[c] + ":", len(idx[c]), "  ".join("%10.1f" % em[c][w] for w in cols)))
    for label, shorts in (("four sets with a file", OWN), ("two sets with no file", NONE), ("the six sets", SIX)):
        print("    %-22s %5s  %s" % (label + ":", "", "  ".join("%10.1f" % mid(w, shorts) for w in cols)))
    print()
    if part == "dev" or args.trial:
        print("  %s: no rule is read" % ("a trial" if args.trial else "the dev parts"))
        return

    # A: does what the cell gives at home reach the device
    a = em["home"]["cd_all"] - em["home"]["nd_all"]
    print("  A: what the cell gives at home %s (the device over the cell answers %.1f %% at home against %.1f %% of "
          "the device with no net, %+.1f; the readers alone: %.1f %% against %.1f %%, %+.1f; %.1f and more -- "
          "reaches the device, %.1f and less -- does not)" % (
              "reaches the device" if a >= REACH else "does not reach the device" if a <= NOT_REACH
              else "reaches the device in part", em["home"]["cd_all"], em["home"]["nd_all"], a, em["home"]["cell"],
              em["home"]["words"], em["home"]["cell"] - em["home"]["words"], REACH, NOT_REACH))
    # N: does the cell lift the skills
    n = mid("cd_all", OWN) - mid("nd_all", OWN)
    print("  N: the cell %s (the four sets with a file, the middle: the device over the cell %.1f %% against %.1f %% "
          "of the device with no net, %+.1f; %s; the readers alone, before a school of the set: %.1f %% against "
          "%.1f %%, %+.1f; %.1f and more -- lifts, %.1f and less -- does not)" % (
              "lifts the skills too" if n >= LIFTS else "does not lift the skills" if n <= NOT_LIFTS
              else "lifts the skills a little", mid("cd_all", OWN), mid("nd_all", OWN), n, ", ".join(
                  "%s %.1f and %.1f" % (NAME[c], em[c]["cd_all"], em[c]["nd_all"]) for c in OWN),
              mid("cell", OWN), mid("words", OWN), mid("cell", OWN) - mid("words", OWN), LIFTS, NOT_LIFTS))
    # R: the files add up over the cell
    home, skill = em["home"]["cd_all"] - em["home"]["cell"], mid("cd_all", OWN) - mid("ck_all", OWN)
    kept, found = home > -PAYS, skill > -PAYS
    print("  R: over the cell the skills %s (at home the device answers %.1f %% against %.1f %% of the reader of "
          "stage 216 alone, %+.1f: the home %s; on the four sets with a file %.1f %% in the middle against %.1f %% "
          "of the files of the sets, %+.1f: the skill %s; the threshold is -%.1f in both)" % (
              "add up as files" if kept and found else "do not add up as files: %s" % (
                  "the home pays and the skill is not found" if not kept and not found
                  else "the home pays" if not kept else "the skill is not found"),
              em["home"]["cd_all"], em["home"]["cell"], home, "is kept" if kept else "pays",
              mid("cd_all", OWN), mid("ck_all", OWN), skill, "is found" if found else "is not found", PAYS))
    # U: the kinds with no file
    u = mid("cd_all", NONE) - mid("cell", NONE)
    print("  U: over the cell the files %s the kinds with no file (DROP and BioASQ: the device answers %.1f %% in "
          "the middle against %.1f %% of the reader of stage 216 alone, %+.1f; the threshold is -%.1f)" % (
              "do not harm" if u > -HARMS else "harm", mid("cd_all", NONE), mid("cell", NONE), u, HARMS))
    # K: 256 examples over the cell
    g_few = {c: em[c]["ck_few"] - em[c]["cell"] for c in OWN}
    g_all = {c: em[c]["ck_all"] - em[c]["cell"] for c in OWN}
    m_few, m_all = float(np.mean(list(g_few.values()))), float(np.mean(list(g_all.values())))
    ratio = m_few / m_all if m_all > 0 else float("nan")
    n_few, n_all = mid("nk_few", OWN) - mid("words", OWN), mid("nk_all", OWN) - mid("words", OWN)
    print("  K: %s (what the file of a set gives over the reader of stage 216 on its set, the middle of the four "
          "sets: %+.1f with %d examples against %+.1f with the whole school -- %.2f of it; %s; with no net: %+.1f "
          "against %+.1f -- %.2f; %.2f and more -- learnt from hundreds, %.2f and less -- not learnt)" % (
              "the whole school gives less than %.1f: the rule is not read" % LEARNT if m_all < LEARNT
              else "over the cell a kind of questions is learnt from hundreds of examples" if ratio >= HALF
              else "over the cell a kind of questions is not learnt from hundreds of examples" if ratio <= QUARTER
              else "over the cell a kind of questions is learnt from hundreds of examples in part",
              m_few, FEW, m_all, ratio, ", ".join("%s %+.1f of %+.1f (%.2f)" % (
                  NAME[c], g_few[c], g_all[c], g_few[c] / g_all[c] if g_all[c] > 0 else float("nan")) for c in OWN),
              n_few, n_all, n_few / n_all if n_all > 0 else float("nan"), HALF, QUARTER))
    # H: the device is wider than its home reader
    wide = mid("cd_all", SIX) - mid("cell", SIX)
    print("  H: over the cell the files %s (the six sets in the middle: the device %.1f %% against %.1f %% of the "
          "reader of stage 216 alone, %+.1f; with the files of %d examples %.1f %%, %+.1f; %.1f and more -- wider, "
          "%.1f and less -- not)" % (
              "make the device wider" if wide >= WIDER else "do not make the device wider" if wide <= NOT_WIDER
              else "make the device a little wider", mid("cd_all", SIX), mid("cell", SIX), wide, FEW,
              mid("cd_few", SIX), mid("cd_few", SIX) - mid("cell", SIX), WIDER, NOT_WIDER))

    def split(x, y):
        only, lost = int((x * (1 - y)).sum()), int(((1 - x) * y).sum())
        return "both right %d, only the first %d, only the second %d (such a split by chance: %.3f)" % (
            int((x * y).sum()), only, lost, V.chance(only, lost))

    # E: the model taught whole, at home (the same school: the questions of SQuAD)
    five188 = [s for s in SIX if s != "news"]
    if args.gpt_home:
        gpt = {}
        for path in [args.gpt_home] + list(args.gpt_other or []):
            for row in rows(path):
                gpt[row["uuid"]] = row["answer"]
        g = {c: score(gpt, c) for c in ["home"] + (five188 if args.gpt_other else [])}
        e = em["home"]["cd_all"] - pct(g["home"][:, 0])
        print("  E: at home the device over the cell answers %s GPT-2 small taught on the same school whole (%.1f %% "
              "against %.1f %%, %+.1f; %d weights -- the cell and five readers -- against %d; the pairs of answers: "
              "%s; %.1f and more -- more often, -%.1f and less -- less often)" % (
                  "more often than" if e >= MORE else "less often than" if e <= -MORE else "as often as",
                  em["home"]["cd_all"], pct(g["home"][:, 0]), e, CELL_WEIGHTS + 5 * READER_WEIGHTS, GPT_WEIGHTS,
                  split(got("call", "home")[:, 0], g["home"][:, 0]), MORE, MORE))
        if args.gpt_other:
            print("  for reading: the five sets of stage 188, where GPT-2 small has seen no school of a set and the "
                  "device has files for three of the five: the device over the cell %.1f %% in the middle, GPT-2 "
                  "small %.1f %% (%s); the two sets where neither has a school (DROP and BioASQ): %.1f %% against "
                  "%.1f %%; the pairs of answers on the five sets: %s" % (
                      mid("cd_all", five188), float(np.mean([pct(g[c][:, 0]) for c in five188])), ", ".join(
                          "%s %.1f and %.1f" % (NAME[c], em[c]["cd_all"], pct(g[c][:, 0])) for c in five188),
                      mid("cd_all", NONE), float(np.mean([pct(g[c][:, 0]) for c in NONE])), split(
                          np.concatenate([got("call", c)[:, 0] for c in five188]),
                          np.concatenate([g[c][:, 0] for c in five188]))))
    print()

    def cost(f):
        own, went, n = [], [], 0
        for i, k in enumerate(KINDS):
            off = pick[f][k] != i
            own.append(marks[f][k][i][off, 0])
            went.append(got(f, k)[off, 0])
            n += int(off.sum())
        own, went = np.concatenate(own), np.concatenate(went)
        return n, pct(own), pct(went)

    n1, a1, b1 = cost("call")
    n0, a0, b0 = cost("nall")
    print("  for reading: a wrong turn of the route: %s (the questions of the five kinds with a file that went to "
          "another file: %d; over the cell their own file answers %.1f %% of them, the file they went to %.1f %%: "
          "%.1f points; with no net: %.1f %% and %.1f %%, %.1f points; %.1f and less -- cheap, %.1f and more -- "
          "dear; at least %d questions)" % (
              "too few to say" if n1 < ENOUGH else "cheap" if a1 - b1 <= CHEAP else "dear" if a1 - b1 >= DEAR
              else "costs a part", n1, a1, b1, a1 - b1, a0, b0, a0 - b0, CHEAP, DEAR, ENOUGH))
    print("  for reading: what a file forgets at home (the exact match at home, to the %.1f %% of the reader of "
          "stage 216): the whole schools: %s; %d examples: %s" % (em["home"]["cell"], ", ".join(
              "%s %.1f (%+.1f)" % (k, pct(marks["call"]["home"][i][:, 0]),
                                   pct(marks["call"]["home"][i][:, 0]) - em["home"]["cell"])
              for i, k in enumerate(KINDS) if i), FEW, ", ".join(
                  "%s %.1f (%+.1f)" % (k, pct(marks["cfew"]["home"][i][:, 0]),
                                       pct(marks["cfew"]["home"][i][:, 0]) - em["home"]["cell"])
                  for i, k in enumerate(KINDS) if i)))
    keeps = lambda who: mid(who, SIX) / em["home"][who]  # noqa: E731
    print("  for reading: the home, the six sets in the middle and the share of the home number the six sets keep: "
          "the device over the cell %.1f, %.1f, %.2f; with the files of %d examples %.1f, %.1f, %.2f; the reader "
          "of stage 216 alone %.1f, %.1f, %.2f; the device with no net %.1f, %.1f, %.2f; words alone %.1f, %.1f, "
          "%.2f; were the best of the five files over the cell taken for every question: %.1f, %.1f" % (
              em["home"]["cd_all"], mid("cd_all", SIX), keeps("cd_all"), FEW, em["home"]["cd_few"],
              mid("cd_few", SIX), keeps("cd_few"), em["home"]["cell"], mid("cell", SIX), keeps("cell"),
              em["home"]["nd_all"], mid("nd_all", SIX), keeps("nd_all"), em["home"]["words"], mid("words", SIX),
              keeps("words"), em["home"]["any"], mid("any", SIX)))
    print("  for reading: the five sets of stage 188 in the middle: the device over the cell %.1f %%, with the "
          "files of %d examples %.1f %%, the reader of stage 216 alone %.1f %%, the device with no net %.1f %%, "
          "words alone %.1f %%" % (mid("cd_all", five188), FEW, mid("cd_few", five188), mid("cell", five188),
                                   mid("nd_all", five188), mid("words", five188)))
    print("  for reading: %d examples over the cell and with no net: the file of the set when the set is known, the "
          "four sets in the middle: %.1f %% against %.1f %%; the devices: at home %.1f %% against %.1f %%, the six "
          "sets %.1f %% against %.1f %%" % (FEW, mid("ck_few", OWN), mid("nk_few", OWN), em["home"]["cd_few"],
                                           em["home"]["nd_few"], mid("cd_few", SIX), mid("nd_few", SIX)))

    def f1(f, shorts):
        return float(np.mean([pct(got(f, c)[:, 1]) for c in shorts]))

    print("  for reading: F1: the device over the cell: at home %.1f %%, the six sets %.1f %%; the device with no "
          "net: %.1f %%, %.1f %%; the reader of stage 216 alone: %.1f %%, %.1f %%" % (
              f1("call", ["home"]), f1("call", SIX), f1("nall", ["home"]), f1("nall", SIX),
              pct(marks["call"]["home"][0][:, 1]), float(np.mean([pct(marks["call"][c][0][:, 1]) for c in SIX]))))
    cat = lambda f: np.concatenate([got(f, c)[:, 0] for c in SETS])  # noqa: E731
    total = sum(len(idx[c]) for c in SETS)
    print("  for reading: the pairs of answers, all the %d questions, the device over the cell against the device "
          "with no net: %s" % (total, split(cat("call"), cat("nall"))))
    print("  for reading: the pairs of answers, at home: the device over the cell against the device with no net: "
          "%s; against the reader of stage 216 alone: %s" % (
              split(got("call", "home")[:, 0], got("nall", "home")[:, 0]),
              split(got("call", "home")[:, 0], marks["call"]["home"][0][:, 0])))
    print("  for reading: the pairs of answers, the four sets with a file: the device over the cell against the "
          "device with no net: %s" % split(np.concatenate([got("call", c)[:, 0] for c in OWN]),
                                           np.concatenate([got("nall", c)[:, 0] for c in OWN])))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("decide")
    c.add_argument("--questions", required=True)
    c.add_argument("--pages", required=True)
    c.add_argument("--law", required=True)
    c.add_argument("--part", required=True, choices=("dev", "test"))
    c.add_argument("--answers", required=True, help="the answers of the nine readers of this stage")
    c.add_argument("--none-all", required=True, help="the answers of the five files of stage 218")
    c.add_argument("--none-few", required=True, help="the answers of the five files of stage 224")
    c.add_argument("--gold-news", required=True)
    c.add_argument("--gpt-home", help="the answers of GPT-2 small at home (gpt176.alone.jsonl of stage 176)")
    c.add_argument("--gpt-other", nargs=2, help="its answers on the two texts of stage 188")
    c.add_argument("--trial", action="store_true")
    args = ap.parse_args()
    {"decide": decide}[args.cmd](args)


if __name__ == "__main__":
    main()
