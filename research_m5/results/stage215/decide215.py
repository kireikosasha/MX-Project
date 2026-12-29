"""Stage 215: the decision.  The device with a cell of words at its work: the reader of stage 209 (mix: over the
counted vector of a word, its look and a small net of our own that reads words, 889 080 weights; the reader has
340 722 weights; nothing is taught here) has answered where the device with no net and the device with the cell of
bytes were asked before --

    alone  every question alone under its own page (alone8 of stage 162): the answers must be those of stage 209
    sole   under the page a search over the words found first (sole8 of stage 168)
    seek   under the page a search over the pieces of words found first (seek8 of stage 193)
    edit   on its page three times: the paragraph as it is (plain), with the answer of another question where its
           answer stood (swap), with a made-up string there (made) (edit8 of stage 159)

next to the device with no net (words of stage 208, asked in stage 211), the device with the cell of bytes (blind of
stage 177 over the frozen cell dm-256) and the reference that writes by itself (GPT-2 small of stage 165).  alone,
sole, seek: an answer is scored by the rules of SQuAD against every answer people gave.  edit: an answer is right
when it is the string that stands on the page.

    python decide215.py --answers data/answers --home ANSWERS209 --gold gold.json
                        --probes alone=F sole=F seek=F edit=F --words alone=F sole=F seek=F edit=F
                        --cell alone=F sole=F seek=F edit=F --reference alone=F sole=F seek=F edit=F [--trial]
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.environ.get("MX_RESULTS") or os.path.join(HERE, ".."), "stage175"))
from span175 import scores_of  # noqa: E402

REACH, LOST, FOLLOW, HALF, REPEATS = 2.5, 1.0, 0.85, 0.60, 0.99
TEXTS = ("alone", "sole", "seek")
WHAT = dict(alone="its own page", sole="the page a search over the words found",
            seek="the page a search over the pieces of words found")
CONDS = (("plain", "the paragraph as it is"),
         ("swap", "the answer of another question stands where the answer stood"),
         ("made", "a made-up string stands there"))
WHO = (("mix", "the device with a cell of words: a counted dictionary, a net of 889 080 weights that reads words, "
               "the reader of 340 722 weights"),
       ("words", "the device with no net: a counted dictionary and the reader, 340 722 weights"),
       ("cell", "the device with the cell of bytes: the frozen cell dm-256 and blind, 1 705 163 weights"),
       ("gpt", "the reference: GPT-2 small taught whole, it writes by itself, 124.4 million weights"))


def pct(v):
    return 100.0 * float(np.mean(v)) if len(v) else float("nan")


def chance(a, b):
    """How often a split at least as uneven as a against b comes by chance when both sides are equally likely."""
    n, k = a + b, min(a, b)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def rows(path):
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def named(pairs):
    out = dict(p.split("=", 1) for p in pairs)
    assert set(out) == set(TEXTS) | {"edit"}, sorted(out)
    return out


def follows(x, yes, half, no):
    return yes if x >= FOLLOW else no if x < HALF else half


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True, help="the folder with mix.{alone,sole,seek,edit}.jsonl")
    ap.add_argument("--home", required=True, help="the folder with mix.alone.jsonl of stage 209")
    ap.add_argument("--gold", required=True, help="the answers people gave (gold175.py)")
    ap.add_argument("--probes", nargs=4, required=True, help="NAME=FILE for alone, sole, seek, edit")
    ap.add_argument("--words", nargs=4, required=True, help="NAME=FILE: the answers of the device with no net")
    ap.add_argument("--cell", nargs=4, required=True, help="NAME=FILE: the answers of the device with the cell")
    ap.add_argument("--reference", nargs=4, required=True, help="NAME=FILE: the answers of the reference")
    ap.add_argument("--trial", action="store_true", help="only what the reader has answered here; no rule is read")
    args = ap.parse_args()
    with open(args.gold) as fh:
        gold = json.load(fh)
    probes = named(args.probes)
    files = dict(words=named(args.words), cell=named(args.cell), gpt=named(args.reference))
    files["mix"] = {t: os.path.join(args.answers, "mix.%s.jsonl" % t) for t in TEXTS + ("edit",)}

    print("Stage 215: the device with a cell of words at its work -- the reader of stage 209 over the counted "
          "dictionary and a small net of our own, asked under a found page and on an edited page, next to the "
          "device with no net, the device with the cell of bytes and the reference")
    print()
    for who, what in WHO:
        print("  %-6s %s" % (who + ":", what))
    print()

    # the states of this stage must be the states of stage 209: the same answers to the questions alone
    here = {str(a["uuid"]): str(a["answer"]) for a in rows(files["mix"]["alone"])}
    there = {str(a["uuid"]): str(a["answer"]) for a in rows(os.path.join(args.home, "mix.alone.jsonl"))}
    common = sorted(set(here) & set(there))
    agree = sum(here[u] == there[u] for u in common)
    print("  the questions alone under their own pages once more: the same answer as in stage 209 at %d of %d "
          "questions" % (agree, len(common)))
    if not common or agree < REPEATS * len(common) or (not args.trial and set(here) != set(there)):
        print("  the states of this stage are not the states of stage 209: no rule is read")
        sys.exit(1)
    print()

    said = {}
    for who, _ in WHO:
        for t in TEXTS:
            said[(who, t)] = {}
            for a in rows(files[who][t]):
                assert str(a["uuid"]) not in said[(who, t)], (who, t, a["uuid"])
                said[(who, t)][str(a["uuid"])] = str(a["answer"])
    part = {t: {str(p["uuid"]): p["part"] for p in rows(probes[t])} for t in TEXTS}
    parts = ("dev", "test")
    em = {}
    for half in parts:
        print("  the %s half, the exact match / F1 against every answer people gave:" % half)
        for t in TEXTS:
            keys = sorted(u for u, h in part[t].items() if h == half)
            if args.trial:
                keys = [u for u in keys if u in said[("mix", t)]]
            line = []
            for who, _ in WHO:
                if not keys or not all(u in said[(who, t)] for u in keys):
                    line.append("%s -" % who)  # the reference has written the test half only
                    continue
                m = np.array([scores_of(said[(who, t)][u], gold[u]) for u in keys]).reshape(-1, 2)
                em[(who, t, half)] = m[:, 0].astype(bool)
                line.append("%s %5.1f / %5.1f" % (who, pct(m[:, 0]), pct(m[:, 1])))
            print("    %-6s %-50s %5d questions: %s" % (t, "(" + WHAT[t] + ")", len(keys), "; ".join(line)))
        print()

    # the edited page: an answer is right when it is the string that stands on the page
    spots = {(str(p["uuid"]), str(p["cond"])): p for p in rows(probes["edit"])}
    got = {}
    for who, _ in WHO:
        got[who] = {}
        for a in rows(files[who]["edit"]):
            key = (str(a["uuid"]), str(a["cond"]))
            assert key in spots and key not in got[who], (who, key)
            got[who][key] = str(a["answer"])
    keys = set(spots)
    for who, _ in WHO:
        if args.trial:
            keys &= set(got[who])
        else:
            assert set(got[who]) == set(spots), "%s has not answered everything of the edited page" % who
    us = {c: sorted(u for u, cc in keys if cc == c) for c, _ in CONDS}
    if not args.trial:
        assert us["plain"] == us["swap"] == us["made"] and us["plain"], "the three pages of a question"
    print("  the edited page (%s): the exact match / F1 with the string on the page, then what the edited pages "
          "keep of the page as it is, then how often the answer that stood there before is given:" % "; ".join(
              "%s -- %s, %d questions" % (c, what, len(us[c])) for c, what in CONDS))
    ed, share = {}, {}
    for who, _ in WHO:
        e, f, old = {}, {}, {}
        for c, _ in CONDS:
            m = np.array([scores_of(got[who][(u, c)], [spots[(u, c)]["obj"]]) for u in us[c]]).reshape(-1, 2)
            ed[(who, c)] = m[:, 0].astype(bool)
            e[c], f[c] = pct(m[:, 0]), pct(m[:, 1])
            old[c] = pct([scores_of(got[who][(u, c)], [spots[(u, c)]["old"]])[0] for u in us[c]])
        share[who] = (e["swap"] / e["plain"] if e["plain"] else float("nan"),
                      e["made"] / e["plain"] if e["plain"] else float("nan"))
        print("    %-6s plain %5.1f / %5.1f, swap %5.1f / %5.1f, made %5.1f / %5.1f; swap to plain %.2f, made to "
              "plain %.2f; the old answer on swap %.1f %%, on made %.1f %%" % (
                  who + ":", e["plain"], f["plain"], e["swap"], f["swap"], e["made"], f["made"], share[who][0],
                  share[who][1], old["swap"], old["made"]))
    print()
    if args.trial:
        print("  a trial: the first bytes of the texts, only what the reader has answered here; no rule is read")
        return

    def split(a, b, x, y):
        only, lost = int((x & ~y).sum()), int((~x & y).sum())
        return "both right %d, only %s %d, only %s %d (such a split by chance: %.3f)" % (
            int((x & y).sum()), a, only, b, lost, chance(only, lost))

    m, w, c, g = (lambda t, who=who: pct(em[(who, t, "test")]) for who in ("mix", "words", "cell", "gpt"))
    home, gap = m("alone") - w("alone"), m("sole") - w("sole")
    print("  Q: what the cell of words adds at home %s (%+.1f points under a found page: %.1f %% against %.1f %% of "
          "the device with no net on the test half under the page a search over the words found; at home %+.1f: "
          "%.1f %% against %.1f %%; %.1f and more is to reach it, %.1f and less is not to); %s" % (
              "reaches the found page" if gap >= REACH else "does not reach the found page" if gap <= LOST
              else "reaches the found page in part", gap, m("sole"), w("sole"), home, m("alone"), w("alone"),
              REACH, LOST, split("mix", "words", em[("mix", "sole", "test")], em[("words", "sole", "test")])))
    print("  E: with the cell of words the device %s (on the page with the answer of another question it gives the "
          "string of the page at %.2f of what it gives on the page as it is; %.2f and more is to follow, less than "
          "%.2f is not to; the device with no net %.2f, with the cell of bytes %.2f, the reference %.2f)" % (
              follows(share["mix"][0], "follows the page", "follows the page by half", "does not follow the page"),
              share["mix"][0], FOLLOW, HALF, share["words"][0], share["cell"][0], share["gpt"][0]))
    print("  M: a string no dictionary holds %s (on the page with a made-up string: %.2f of the page as it is; "
          "the same thresholds; the device with no net %.2f, with the cell of bytes %.2f, the reference %.2f)" % (
              follows(share["mix"][1], "is taken as well", "is taken by half", "is not taken"),
              share["mix"][1], share["words"][1], share["cell"][1], share["gpt"][1]))
    gap = m("seek") - w("seek")
    print("  for reading: under the page a search over the pieces of words found: %.1f %% against %.1f %% of the "
          "device with no net (%+.1f); %s" % (
              m("seek"), w("seek"), gap,
              split("mix", "words", em[("mix", "seek", "test")], em[("words", "seek", "test")])))
    for t in ("sole", "seek"):
        print("  for reading: %s, against the device with the cell of bytes %+.1f (%.1f %% against %.1f %%; %s); "
              "against the reference %+.1f (%.1f %% against %.1f %%; %s)" % (
                  WHAT[t], m(t) - c(t), m(t), c(t), split("mix", "cell", em[("mix", t, "test")],
                                                         em[("cell", t, "test")]),
                  m(t) - g(t), m(t), g(t), split("mix", "gpt", em[("mix", t, "test")], em[("gpt", t, "test")])))
    print("  for reading: what the search costs, from the own page to the found one: with the cell of words %+.1f "
          "and %+.1f (the words, the pieces of words), with no net %+.1f and %+.1f, with the cell of bytes %+.1f "
          "and %+.1f" % (m("sole") - m("alone"), m("seek") - m("alone"), w("sole") - w("alone"),
                         w("seek") - w("alone"), c("sole") - c("alone"), c("seek") - c("alone")))
    for cond in ("plain", "swap", "made"):
        print("  for reading: the edited page, %s: mix and words: %s; mix and cell: %s; mix and the reference: %s" % (
            cond, split("mix", "words", ed[("mix", cond)], ed[("words", cond)]),
            split("mix", "cell", ed[("mix", cond)], ed[("cell", cond)]),
            split("mix", "gpt", ed[("mix", cond)], ed[("gpt", cond)])))
    p = ed[("mix", "plain")]
    print("  for reading: of the %d questions the device with the cell of words answers right on the page as it "
          "is, it answers right on swap %.1f %%, on made %.1f %%" % (
              int(p.sum()), pct(ed[("mix", "swap")][p]), pct(ed[("mix", "made")][p])))


if __name__ == "__main__":
    main()
