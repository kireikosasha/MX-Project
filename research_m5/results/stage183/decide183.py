"""Stage 183: the decision.  The text edit8 of stage 159 holds every question alone on its page three times: the
paragraph as it is (plain), with the answer of another question in every place where its answer stood (swap), with a
made-up string there (made).  The device without the pointers (blind of stage 177), the device with them (look of
stage 175) and the reference that writes by itself (GPT-2 small of stage 165, gen176.py) have answered.  An answer
is right when it is, by the rules of SQuAD, the string that stands on the page: the answer people gave on the page
as it is, the other question's answer on the swapped page, the made-up string on the made page.

    python decide183.py --answers data/answers --reference data --probes ../stage159/data/edit-probes.jsonl
                        --gold ../stage175/data/gold.json [--trial]
"""
import argparse
import collections
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage175"))
from span175 import scores_of  # noqa: E402

FOLLOW, HALF, SAME = 0.85, 0.60, 3.0
CELL, READER, POINTERS = 1364441, 340722, 1019842 + 204706
CONDS = (("plain", "the paragraph as it is"),
         ("swap", "the answer of another question stands where the answer stood"),
         ("made", "a made-up string stands there"))
WHO = (("blind", "the device without the pointers"), ("look", "the device with the pointers"),
       ("gpt", "the reference that writes by itself"))


def pct(v):
    return 100.0 * float(np.mean(v)) if len(v) else float("nan")


def chance(a, b):
    """How often a split at least as uneven as a against b comes by chance when both sides are equally likely."""
    n, k = a + b, min(a, b)
    if n == 0:
        return 1.0
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n)


def answers(path):
    out = {}
    with open(path) as fh:
        for r in map(json.loads, fh):
            key = (str(r["uuid"]), str(r["cond"]))
            assert key not in out, key
            out[key] = str(r["answer"])
    return out


def follows(x, yes, half, no):
    return yes if x >= FOLLOW else no if x < HALF else half


def often(d):
    return "more often than" if d >= SAME else "less often than" if d <= -SAME else "as often as"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True, help="the folder with blind.edit.jsonl and look.edit.jsonl")
    ap.add_argument("--reference", required=True, help="the folder with gpt176.edit.jsonl")
    ap.add_argument("--probes", required=True, help="edit-probes.jsonl of stage 159")
    ap.add_argument("--gold", required=True, help="the answers people gave (gold175.py)")
    ap.add_argument("--trial", action="store_true", help="a trial: only what every side has answered, no rule")
    args = ap.parse_args()
    probes = {}
    with open(args.probes) as fh:
        for p in map(json.loads, fh):
            probes[(str(p["uuid"]), str(p["cond"]))] = p
    with open(args.gold) as fh:
        gold = json.load(fh)
    got = {"blind": answers(os.path.join(args.answers, "blind.edit.jsonl")),
           "look": answers(os.path.join(args.answers, "look.edit.jsonl")),
           "gpt": answers(os.path.join(args.reference, "gpt176.edit.jsonl"))}
    keys = set(probes)
    for who, _ in WHO:
        assert set(got[who]) <= set(probes), who
        if args.trial:
            keys &= set(got[who])
        else:
            assert set(got[who]) == set(probes), "%s has not answered everything" % who
    us = {c: sorted(u for u, cc in keys if cc == c) for c, _ in CONDS}
    if not args.trial:
        assert us["plain"] == us["swap"] == us["made"] and us["plain"], "the three pages of a question"
    em, f1, old, full = {}, {}, {}, {}
    for who, _ in WHO:
        for c, _ in CONDS:
            m = [scores_of(got[who][(u, c)], [probes[(u, c)]["obj"]]) for u in us[c]]
            em[(who, c)] = np.array([a for a, _ in m], dtype=bool)
            f1[(who, c)] = np.array([b for _, b in m])
            # the answer that stood on the page before the edit: it stands there no more
            old[(who, c)] = np.array([scores_of(got[who][(u, c)], [probes[(u, c)]["old"]])[0] for u in us[c]],
                                     dtype=bool)
        m = [scores_of(got[who][(u, "plain")], gold[u]) for u in us["plain"]]
        full[who] = (pct([a for a, _ in m]), pct([b for _, b in m]))

    print("Stage 183: the page is edited -- the device without the pointers (%d weights), the device with them (%d) "
          "and the reference that writes by itself (GPT-2 small, 124.4 million); an answer is right when it is the "
          "string that stands on the page" % (CELL + READER, CELL + POINTERS + READER))
    print()
    for c, what in CONDS:
        print("  %-5s %s: %d questions" % (c, what, len(us[c])))
    print()
    print("  the exact match / F1 with the string on the page, per cent; then the share of the page as it is that "
          "the edited pages keep:")
    share = {}
    for who, what in WHO:
        e = {c: pct(em[(who, c)]) for c, _ in CONDS}
        f = {c: pct(f1[(who, c)]) for c, _ in CONDS}
        share[who] = (e["swap"] / e["plain"] if e["plain"] else float("nan"),
                      e["made"] / e["plain"] if e["plain"] else float("nan"))
        print("    %-5s (%s): plain %5.1f / %5.1f, swap %5.1f / %5.1f, made %5.1f / %5.1f; swap to plain %.2f, made "
              "to plain %.2f" % (who, what, e["plain"], f["plain"], e["swap"], f["swap"], e["made"], f["made"],
                                 share[who][0], share[who][1]))
    print()
    print("  the page as it is against every answer people gave (the measure of stages 175-179): %s" % "; ".join(
        "%s %.1f / %.1f" % (who, full[who][0], full[who][1]) for who, _ in WHO))
    print("  the answer that stood there before the edit is given: %s" % "; ".join(
        "%s on swap %.1f %%, on made %.1f %%" % (who, pct(old[(who, "swap")]), pct(old[(who, "made")]))
        for who, _ in WHO))
    d = {}
    for c in ("plain", "swap", "made"):
        b, g = em[("blind", c)], em[("gpt", c)]
        d[c] = pct(b) - pct(g)
        ob, og = int((b & ~g).sum()), int((~b & g).sum())
        print("  %-5s blind and the reference: both right %d, only blind %d, only the reference %d, neither %d (such "
              "a split by chance: %.3f)" % (c, int((b & g).sum()), ob, og, int((~b & ~g).sum()), chance(ob, og)))
    if not args.trial:
        for who in ("blind", "gpt"):
            p = em[(who, "plain")]
            print("  of the questions %s answers right on the page as it is (%d), it answers right on swap %.1f %%, "
                  "on made %.1f %%" % (who, int(p.sum()), pct(em[(who, "swap")][p]), pct(em[(who, "made")][p])))
        for name, field, order in (("kind", "kind", None), ("words", "words", None)):
            groups = collections.defaultdict(list)
            for i, u in enumerate(us["plain"]):
                v = probes[(u, "plain")][field]
                groups[min(int(v), 4) if field == "words" else str(v)].append(i)
            for v in sorted(groups):
                idx = np.array(groups[v])
                print("    by the %s of the answer, %s%s (%d): blind plain %.1f, swap %.1f, made %.1f; the reference "
                      "plain %.1f, swap %.1f, made %.1f" % (
                          name, v, " or more" if field == "words" and v == 4 else "", len(idx),
                          pct(em[("blind", "plain")][idx]), pct(em[("blind", "swap")][idx]),
                          pct(em[("blind", "made")][idx]), pct(em[("gpt", "plain")][idx]),
                          pct(em[("gpt", "swap")][idx]), pct(em[("gpt", "made")][idx])))
    print()
    if args.trial:
        print("  a trial: no rule is read")
        return
    a, b = share["blind"]
    print("  A: %s (the swapped page keeps %.2f of the exact match of the page as it is; %.2f and more is to follow, "
          "less than %.2f is not to)" % (
              follows(a, "the device without the pointers follows the page",
                      "the device without the pointers follows the page by a half",
                      "the device without the pointers does not follow the page"), a, FOLLOW, HALF))
    print("  B: %s (the made-up string keeps %.2f; the same thresholds)" % (
        follows(b, "the device without the pointers reads what stands nowhere as well",
                "the device without the pointers reads what stands nowhere by a half",
                "the device without the pointers does not read what stands nowhere"), b))
    print("  C: on the swapped page the device without the pointers gives the answer %s the reference (%+.1f points "
          "of the exact match; the threshold is %.1f)" % (often(d["swap"]), d["swap"], SAME))
    print("  D: the made-up string the device without the pointers gives %s the reference (%+.1f points; the "
          "threshold is %.1f)" % (often(d["made"]), d["made"], SAME))
    print("  the reference keeps %.2f on the swapped page and %.2f on the made-up string; the device with the "
          "pointers %.2f and %.2f" % (share["gpt"][0], share["gpt"][1], share["look"][0], share["look"][1]))


if __name__ == "__main__":
    main()
