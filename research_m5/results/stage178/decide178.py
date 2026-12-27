"""Stage 178: the decision of the notebook.  The answers the third readers gave (stage177/span177.py read) and the
answers the reference wrote by itself (stage176/gen176.py) are scored by the rules of SQuAD against every answer
people gave; the reader is chosen by the dev half of the questions alone, and the rules of the stages 175 (A, B, C,
D, V) and 176 (E, F, G) are read on the test half, in their words; so are the rules on the reader that gets nothing
of the first and the second reading (free): P of stage 177 on the dev half, N and M of stage 179 on the test half.
Two rules are the notebook's own: H -- the
third reading of the processor is repeated (the exact match of span and of look on the test half of the questions
alone within 2.0 points of stage 175), K -- a bigger reader (the best of big, wide and long against the better of
span and look on the dev half).

    python decide178.py --data DIR --gold gold.json --readers span look free [big wide long longfree]
                        --alone PROBES LL [--sole PROBES LL] [--reference DIR] [--part dev]

DIR/answers/READER.TEXT.jsonl: the answers of a reader; LL: what the device kept of its reading of the text (the
log-probability of every byte); --reference DIR: DIR/gpt176.TEXT.jsonl.  --part dev: a trial, no rule is decided.
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage175"))
from span175 import scores_of  # noqa: E402

HALF = math.log(0.5)
WHAT = dict(span="goes over the words", look="also looks at the words of the question",
            big="looks at the words of the question, 256 units in two layers",
            wide="big that gets 256 numbers of a word, not 64", long="wide, taught three times as long",
            free="look that gets nothing of the first and the second reading",
            longfree="long that gets nothing of the first and the second reading")
BIGGER = ("big", "wide", "long")
PAGE = dict(alone="the question alone under its page", sole="the question alone under the page a search found")
SAME, WINDOW, LOGISTIC, HOLDS, CLEANS, HELPS, ENDS = 3.0, 20.2, 51.0, 0.75, 3.0, 2.0, 90.0
SEEN = dict(span=51.0, look=51.7)  # stage 175 on the processor: the exact match on the test half, the questions alone
REPEATS = 2.0


def lines(path):
    with open(path) as fh:
        return [json.loads(l) for l in fh]


def pct(flags):
    return 100.0 * float(np.mean(flags)) if len(flags) else float("nan")


def marked(rows, gold, part):
    """The answers of one half with their marks: uuid -> the row."""
    out = {}
    for r in rows:
        if r["part"] == part:
            r["em"], r["f1"] = scores_of(r["answer"], gold[r["uuid"]])
            assert r["uuid"] not in out
            out[r["uuid"]] = r
    return out


def more(d):
    return "more often than" if d >= SAME else "less often than" if d <= -SAME else "as often as"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--readers", nargs="+", required=True)
    ap.add_argument("--alone", nargs=2, required=True, metavar=("PROBES", "LL"))
    ap.add_argument("--sole", nargs=2, metavar=("PROBES", "LL"))
    ap.add_argument("--reference", help="the folder with gpt176.TEXT.jsonl")
    ap.add_argument("--part", choices=("dev",), help="a trial: the dev half only, no rule is decided")
    args = ap.parse_args()
    with open(args.gold) as fh:
        gold = json.load(fh)
    texts = [("alone",) + tuple(args.alone)] + ([("sole",) + tuple(args.sole)] if args.sole else [])
    parts = ("dev",) if args.part else ("dev", "test")
    probes, written, got, ref = {}, {}, {}, {}
    for text, path, ll in texts:
        ll = np.load(ll)
        for part in parts:
            ps = {p["uuid"]: p for p in lines(path) if p["part"] == part}
            probes[(text, part)] = ps
            written[(text, part)] = {u: bool((ll[p["at"]:p["at"] + p["length"]] > HALF).all()) for u, p in ps.items()}
            for reader in args.readers:
                rows = marked(lines(os.path.join(args.data, "answers", "%s.%s.jsonl" % (reader, text))), gold, part)
                assert set(rows) == set(ps), "%s on %s (%s): %d answers for %d questions" % (
                    reader, text, part, len(rows), len(ps))
                got[(reader, text, part)] = rows
            if args.reference:
                ref[(text, part)] = marked(lines(os.path.join(args.reference, "gpt176.%s.jsonl" % text)), gold, part)

    def marks(reader, text, part):
        rows = list(got[(reader, text, part)].values())
        return pct([r["em"] for r in rows]), pct([r["f1"] for r in rows]), len(rows)

    print("Stage 178: the device gives its answers by itself (the third reading of stage 175) next to the reference "
          "that writes its answers by itself (stage 176)")
    print()
    print("  the dev half of the questions alone (the reader is chosen here):")
    dev = {r: marks(r, "alone", "dev") for r in args.readers}
    for r in args.readers:
        print("    %-5s (%s): the exact match %5.1f %%, F1 %5.1f %% of %d answers" % ((r, WHAT.get(r, r)) + dev[r]))
    best = max(args.readers, key=lambda r: (dev[r][0], dev[r][1]))
    print("  the reader taken is %s" % best)
    if "span" in dev and "look" in dev:
        d = dev["look"][0] - dev["span"][0]
        print("  V: looking at the words of the question %s (%+.1f points of the exact match on the dev half; the "
              "threshold is %.1f)" % ("helps" if d >= HELPS else "hurts" if d <= -HELPS else "changes little", d, HELPS))
    if "free" in dev and "look" in dev:
        d = dev["free"][0] - dev["look"][0]
        print("  P: %s (free %+.1f points of the exact match to look on the dev half; the threshold is %.1f)" % (
            "the two readings are in the way of the third" if d >= HELPS else
            "the third reading stands on the two readings" if d <= -HELPS else
            "the third reading does without the two readings", d, HELPS))
    print()
    res = {}
    for text, _, _ in texts:
        print("  %s (%s):" % (text, PAGE[text]))
        for part in parts:
            rows, us = got[(best, text, part)], sorted(got[(best, text, part)])
            em = np.array([rows[u]["em"] for u in us], dtype=bool)
            wr = np.array([written[(text, part)][u] for u in us])
            res[(text, part)] = dict(em=pct(em), f1=marks(best, text, part)[1], written=pct(wr), rows=rows, us=us,
                                     hit=em)
            print("    the %-4s half, %d questions: the exact match %5.1f %%, F1 %5.1f %%; the device followed the "
                  "answer (every byte more than a half) at %5.1f %%; both at %.1f %%; the answer is a run among the "
                  "candidates at %.1f %%" % (part, len(us), pct(em), res[(text, part)]["f1"], pct(wr), pct(em & wr),
                                             pct([rows[u]["reach"] for u in us])))
            for other in args.readers:
                if other != best:
                    print("        %-5s: the exact match %5.1f %%, F1 %5.1f %%" % ((other,) + marks(other, text, part)[:2]))
            wrote = ref.get((text, part))
            if wrote:
                some = [u for u in us if u in wrote]
                r_em = np.array([wrote[u]["em"] for u in some], dtype=bool)
                d_em = np.array([rows[u]["em"] for u in some], dtype=bool)
                res[(text, part)].update(ref=pct(r_em), ended=pct([wrote[u]["ended"] for u in some]), some=len(some),
                                         d_some=pct(d_em))
                print("        the reference by itself (GPT-2 small, %d answers): the exact match %5.1f %%, F1 %5.1f %%; "
                      "the line ended at %.1f %% of its answers; both right %d, only the device %d, only the "
                      "reference %d, neither %d" % (
                          len(some), pct(r_em), pct([wrote[u]["f1"] for u in some]), res[(text, part)]["ended"],
                          int((d_em & r_em).sum()), int((d_em & ~r_em).sum()), int((~d_em & r_em).sum()),
                          int((~d_em & ~r_em).sum())))
    if args.part:
        print("  a trial: the test half is not read, no rule is decided")
        return
    print()
    a = res[("alone", "test")]
    d = a["em"] - a["written"]
    print("  A: on its own page the device gives the answer %s it followed it (the exact match %.1f %% against %.1f %% "
          "followed: %+.1f points; the threshold is %.1f)" % (more(d), a["em"], a["written"], d, SAME))
    print("  B: F1 %.1f %% is %s (the sliding window of the paper of SQuAD has %.1f %%, its logistic regression "
          "%.1f %%, on the whole dev set)" % (
              a["f1"], "at the level of the logistic regression of the paper of SQuAD or above" if a["f1"] >= LOGISTIC
              else "between the sliding window and the logistic regression of the paper of SQuAD" if a["f1"] > WINDOW
              else "not above the sliding window of the paper of SQuAD", WINDOW, LOGISTIC))
    s = res.get(("sole", "test"))
    if s:
        ratio = s["em"] / max(a["em"], 1e-9)
        found = np.array([bool(probes[("sole", "test")][u]["found"]) for u in s["us"]])
        print("  C: %s: on the page a search found the exact match is %.1f %%, %.2f of %.1f %% on the page given (the "
              "threshold is %.2f); the search finds the page of the question at %.1f %%: the exact match there "
              "%.1f %%, on the other pages %.1f %%" % (
                  "the search holds the answer" if ratio >= HOLDS else "the search drops the answer", s["em"], ratio,
                  a["em"], HOLDS, pct(found), pct(s["hit"][found]), pct(s["hit"][~found])))
        judge = np.array([s["rows"][u]["judge"] for u in s["us"]], dtype=np.float64)
        if np.isfinite(judge).all():
            loud = judge <= 0.5
            d = pct(s["hit"][loud]) - s["em"]
            print("  D: %s: where the judge speaks (\"none of them\" at most a half: %d of %d questions, %.1f %%) the "
                  "exact match is %.1f %% against %.1f %% of all (%+.1f points; the threshold is %.1f); of all the "
                  "questions the device with the judge answers right %.1f %%" % (
                      "silence by the judge cleans the answers given" if d >= CLEANS else
                      "silence by the judge does not clean the answers given", int(loud.sum()), len(loud), pct(loud),
                      pct(s["hit"][loud]), s["em"], d, CLEANS, 100.0 * float((s["hit"] & loud).mean())))
        else:
            print("  D: not decided -- the judge was not asked")
    else:
        print("  C, D: not decided -- the page a search found first is not read")
    if "ref" in a:
        d = a["d_some"] - a["ref"]
        print("  E: on its own page the device gives the answer %s the reference (%+.1f points of the exact match; the "
              "threshold is %.1f)" % (more(d), d, SAME))
        if s and "ref" in s:
            d = s["d_some"] - s["ref"]
            print("  F: on the page a search found the device gives the answer %s the reference (%+.1f points of the "
                  "exact match; the threshold is %.1f)" % (more(d), d, SAME))
        print("  G: %s (%.1f %% of its answers on its own page end with the end of a line before 40 tokens; the "
              "threshold is %.0f %%)" % ("the reference ends its answers" if a["ended"] >= ENDS else
                                        "the reference does not always end its answers", a["ended"], ENDS))
    else:
        print("  E, F, G: not decided -- the reference has not written")
    if "free" in args.readers and "look" in args.readers:
        for rule, text, where in (("N", "alone", "on its own page"), ("M", "sole", "on the page a search found")):
            if (text, "test") in res:
                d = marks("free", text, "test")[0] - marks("look", text, "test")[0]
                print("  %s: %s %s (free %+.1f points of the exact match to look; the threshold is %.1f)" % (
                    rule, where, "the two readings are in the way of the answer" if d >= HELPS else
                    "the answer needs the two readings" if d <= -HELPS else "the answer does without the two readings",
                    d, HELPS))
    seen = [(r, marks(r, "alone", "test")[0]) for r in args.readers if r in SEEN]
    if seen:
        print("  H: the third reading of the processor is %s (%s; the threshold is %.1f points)" % (
            "repeated" if all(abs(m - SEEN[r]) <= REPEATS for r, m in seen) else "not repeated",
            "; ".join("%s: the exact match %.1f %% against %.1f %% on the processor, %+.1f" % (r, m, SEEN[r], m - SEEN[r])
                      for r, m in seen), REPEATS))
    small = [dev[r][0] for r in ("span", "look") if r in dev]
    bigger = [r for r in BIGGER if r in dev]
    if bigger and small:
        top = max(bigger, key=lambda r: (dev[r][0], dev[r][1]))
        d = dev[top][0] - max(small)
        print("  K: a bigger reader %s (the best of %s is %s: %+.1f points of the exact match to the better of span and "
              "look on the dev half; the threshold is %.1f)" % (
                  "helps" if d >= HELPS else "hurts" if d <= -HELPS else "changes little", ", ".join(bigger), top, d,
                  HELPS))


if __name__ == "__main__":
    main()
