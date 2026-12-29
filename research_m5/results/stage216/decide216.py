"""Stage 216: the decision.  A ladder of cells of words: over a dictionary counted from the library a small net of
our own reads words (cell216.py: taught on plain text to tell the next word and the word before), each cell of the
ladder on so much text and so wide; over the dictionary and the cell (the states mix of stage 209) the reader of the
device (128 units, 1 layer, 340 722 weights) was taught in the school of SQuAD (grow216.sh), and it answered the
questions of SQuAD alone under their pages (alone8) and the questions of the five other sets of stage 188.  An
answer is scored by the rules of SQuAD against every answer of the list of its question.

    python decide216.py --work WORK --rungs HIDDEN-MB-EPOCHS [HIDDEN-MB-EPOCHS ...] [--library MB] [--base FOLDER]
                        [--trial]

--work     the folder of grow216.sh: gold.json, other/, logs/, rungs/NAME/answers/reader.{alone,o1,o2}.jsonl
--library  MB of the library the dictionary was counted from (the numbers of the processor are of 900)
--base     the folder with mix.{alone,o1,o2}.jsonl of stage 209: the answers of the first cell on the processor,
           for the pairs of answers when the rung 256-89-2 is not in the ladder
--trial    the dev parts only, and of them the questions the trial has answered; no rule is read
"""
import argparse
import json
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.environ.get("MX_RESULTS") or os.path.join(HERE, ".."), "stage188"))
from decide188 import SETS, pct, rows, scores_of  # noqa: E402  (it puts stage 175 on the path)

BROAD, NARROW, REPEAT, GROWS, FLAT, ABOVE = 0.55, 0.47, 2.0, 1.5, 0.5, 1.0
FIVE = tuple(short for short, _, _ in SETS)
NAME = {short: name for short, name, _ in SETS}
FIRST, MORE, WIDER = "256-89-2", "256-356-1", "512-356-1"
# the numbers of the processor, the test parts, the exact match: at home; the five sets in the order of FIVE
BASE = dict(what="on the processor: the cell of 256 units taught on 89 MB, 2 epochs (stage 209, mix)",
            weights=889080 + 340722, home=59.6, five=(43.9, 33.4, 7.5, 20.4, 25.7))
# the second rung as the processor has gone it (stage 216); it is printed for reading, no rule looks at it
SECOND = dict(what="on the processor: the cell of 256 units taught on 356 MB, 1 epoch (stage 216)",
              weights=889080 + 340722, home=60.7, five=(45.1, 33.6, 7.7, 21.9, 24.0))
KNOWN = (
    dict(what="no net: the dictionary and the reader (stage 208)", weights=340722, home=55.8,
         five=(42.7, 31.4, 6.8, 18.1, 29.0)),
    dict(what="the device with the cell of bytes: the frozen cell dm-256 and blind (stages 177, 188)",
         weights=1364441 + 340722, home=56.1, five=(39.2, 28.9, 6.1, 18.6, 28.0)),
    dict(what="BERT-tiny frozen and the reader (stage 205)", weights=4369408 + 340722, home=58.1,
         five=(41.0, 30.1, 6.2, 19.2, 25.1)),
    dict(what="BERT-mini frozen and the reader (stage 207)", weights=11104768 + 340722, home=61.47,
         five=(44.37, 35.48, 9.89, 22.67, 26.77)),
    dict(what="BERT-mini taught whole in the same school (stages 184, 200)", weights=11105282, home=63.0,
         five=(46.6, 36.2, 9.8, 30.1, 31.6)),
    dict(what="GPT-2 small taught whole in the same school, it writes its answer (stages 165, 188)",
         weights=124439808, home=54.2, five=(57.3, 27.5, 12.2, 33.6, 33.0)),
)
FROZEN, WHOLE, WRITES = KNOWN[3], KNOWN[4], KNOWN[5]


def chance(a, b):
    """How often a split at least as uneven as a against b comes by chance when both sides are equally likely
    (whole numbers all the way: the split of thousands of questions does not fit a float)."""
    n, k = a + b, min(a, b)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def middle(five):
    return float(np.mean(five))


def grows(gap):
    return "grows" if gap >= GROWS else ("does not grow" if gap <= FLAT else "grows a little")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--rungs", nargs="+", required=True)
    ap.add_argument("--library", type=int, default=900)
    ap.add_argument("--base", default="")
    ap.add_argument("--trial", action="store_true")
    args = ap.parse_args()
    W = args.work
    with open(os.path.join(W, "gold.json")) as fh:
        gold = json.load(fh)
    with open(os.path.join(W, "other", "gold.json")) as fh:
        gold.update(json.load(fh))
    probes = {}
    for n in (1, 2):
        for p in rows(os.path.join(W, "other", "other-probes-%d.jsonl" % n)):
            probes[p["uuid"]] = p
    for p in rows(os.path.join(W, "texts", "alone-probes.jsonl")):
        probes[p["uuid"]] = dict(p, cond="alone")
    parts = ("dev",) if args.trial else ("dev", "test")
    said, about = {}, {}
    for rung in args.rungs:
        assert re.fullmatch(r"\d+-\d+-[\d.]+", rung), "a cell is HIDDEN-MB-EPOCHS, not %s" % rung
        said[rung] = {}
        for text in ("alone", "o1", "o2"):
            for a in rows(os.path.join(W, "rungs", rung, "answers", "reader.%s.jsonl" % text)):
                assert a["uuid"] not in said[rung]
                said[rung][a["uuid"]] = a
        hidden, mb, epochs = rung.split("-")
        about[rung] = dict(hidden=int(hidden), mb=int(mb), epochs=float(epochs), weights=0, cell="", bits="",
                           taught="", seconds=0)
        log = os.path.join(W, "logs", "cell-%s.log" % rung)
        if os.path.exists(log):
            with open(log) as fh:
                text = fh.read()
            found = re.search(r"teach done: \S+ kept, (\d+) weights in the two halves.*\((\d+) s\)", text)
            if found:
                about[rung]["weights"] = int(found.group(1))
                about[rung]["cell"] = "%d minutes of its school%s" % (
                    round(int(found.group(2)) / 60), re.sub(r".*teach on (\S+):.*", r" on \1", next(
                        (x for x in text.split("\n") if "CELL216 teach on" in x), ""), flags=re.S))
            bits = re.findall(r"on the kept words ([\d.]+) bits", text)
            if len(bits) >= 2:  # the last look of each half
                left = [x for x in text.split("\n") if x.startswith("from left to right") and "kept words" in x]
                right = [x for x in text.split("\n") if x.startswith("from right to left") and "kept words" in x]
                if left and right:
                    about[rung]["bits"] = "%s and %s bits to tell the next word" % (
                        re.search(r"on the kept words ([\d.]+) bits", left[-1]).group(1),
                        re.search(r"on the kept words ([\d.]+) bits", right[-1]).group(1))
        log = os.path.join(W, "logs", "teach-%s.log" % rung)
        if os.path.exists(log):
            with open(log) as fh:
                lines = fh.read().split("\n")
            done = next((x for x in lines if "teach done" in x), "")
            took = re.search(r"\((\d+) s\)\s*$", done)
            about[rung]["seconds"] = int(took.group(1)) if took else 0
            about[rung]["taught"] = " ".join(
                s for s in (next((re.sub(r".*teach on (\S+) .*", r"the reader is taught on \1", x) for x in lines
                                  if "SPAN177 teach on" in x), ""),
                            re.sub(r".*kept (epoch \d+ of \d+).*", r"kept \1", done) if done else "") if s)
    base = {}
    if args.base and FIRST not in args.rungs and not args.trial:
        for text in ("alone", "o1", "o2"):
            for a in rows(os.path.join(args.base, "mix.%s.jsonl" % text)):
                base[a["uuid"]] = a

    def keys_of(cond, part, rung):
        keys = sorted(u for u, p in probes.items() if p["cond"] == cond and p["part"] == part)
        if args.trial:
            keys = [u for u in keys if u in said[rung]]
        else:
            assert all(u in said[rung] for u in keys), "%s has not answered all of %s, %s" % (rung, cond, part)
        return keys

    def marks(answers, keys):
        return np.array([scores_of(answers[u]["answer"], gold[u]) for u in keys]).reshape(-1, 2)

    print("Stage 216: a ladder of cells of words -- a library, a dictionary counted from its first %d MB, a small "
          "net of our own that reads words (taught on plain text, on so much of it and so wide), and the reader of "
          "the device (340 722 weights) over the dictionary and the net, taught in the school of SQuAD" % args.library)
    print()
    for rung in args.rungs:
        a = about[rung]
        print("  %-11s a cell of %s weights: %d units a half, %d MB of text, %g epoch%s%s%s; %s%s" % (
            rung + ":", a["weights"] or "?", a["hidden"], a["mb"], a["epochs"], "" if a["epochs"] == 1 else "s",
            ", " + a["cell"] if a["cell"] else "", ", " + a["bits"] if a["bits"] else "", a["taught"] or "?",
            ", %d minutes of its school" % round(a["seconds"] / 60) if a["seconds"] else ""))
    print()
    home, five, f1 = {}, {}, {}
    for part in parts:
        home[part], five[part], f1[part] = {}, {}, {}
        print("  the %s part, the exact match (at home also F1); the five other sets; their middle; what the reader "
              "keeps of its home number:" % part)
        print("    %-11s %14s   %s   %6s  %5s" % (
            "", "at home", "  ".join("%6s" % s for s in FIVE), "middle", "keeps"))
        for rung in args.rungs:
            keys = keys_of("alone", part, rung)
            got = marks(said[rung], keys) if keys else np.zeros((0, 2))
            home[part][rung], f1[part][rung] = pct(got[:, 0]), pct(got[:, 1])
            line, vals = [], []
            for short in FIVE:
                keys = keys_of(short, part, rung)
                if keys:
                    vals.append(pct(marks(said[rung], keys)[:, 0]))
                    line.append("%6.1f" % vals[-1])
                else:
                    line.append("%6s" % "-")
            whole = len(vals) == len(FIVE)
            five[part][rung] = tuple(vals) if whole else None
            mid = middle(vals) if vals else float("nan")
            print("    %-11s %5.1f / %5.1f   %s   %6.1f%s %5s" % (
                rung + ":", home[part][rung], f1[part][rung], "  ".join(line), mid, " " if whole else "*",
                "%.2f" % (mid / home[part][rung]) if home[part][rung] > 0 else "-"))
        if part == "test":
            for ref in (BASE, SECOND) + KNOWN:
                print("    %-11s %5.1f           %s   %6.1f  %5.2f   %s, %d weights" % (
                    "", ref["home"], "  ".join("%6.1f" % v for v in ref["five"]), middle(ref["five"]),
                    middle(ref["five"]) / ref["home"], ref["what"], ref["weights"]))
        print()
    if args.trial:
        print("  a trial: the first bytes of the texts, a small cell on a little text, a few blocks of the school, "
              "the dev parts only (* the middle of the sets that have questions there); no rule is read")
        return
    h, f, d = home["test"], five["test"], home["dev"]
    mid = {rung: middle(f[rung]) for rung in args.rungs}
    share = {rung: mid[rung] / h[rung] for rung in args.rungs}
    if FIRST in args.rungs and args.library == 900:
        gaps = (h[FIRST] - BASE["home"], mid[FIRST] - middle(BASE["five"]))
        print("  H: the numbers of the processor %s (the cell of 256 units on 89 MB: at home %.1f %% against %.1f %% "
              "on the processor, %+.1f; in the middle of the five sets %.1f %% against %.1f %%, %+.1f; the "
              "threshold is %.1f)" % ("are repeated" if max(abs(g) for g in gaps) <= REPEAT else "are not repeated",
                                      h[FIRST], BASE["home"], gaps[0], mid[FIRST], middle(BASE["five"]), gaps[1],
                                      REPEAT))
    else:
        print("  H: not read (the cell %s is not in the ladder, or the dictionary is not of 900 MB)" % FIRST)
    if MORE in args.rungs:
        here = FIRST in args.rungs
        low, lowmid = (h[FIRST], mid[FIRST]) if here else (BASE["home"], middle(BASE["five"]))
        gap = h[MORE] - low
        print("  G: with more text the cell of words %s (%+.1f points at home from 89 MB, 2 epochs to 356 MB, 1 "
              "epoch -- four times the text, twice the steps -- at 256 units: %.1f %% against %.1f %%%s; %.1f and "
              "more is to grow, %.1f and less is not to); the questions of other people %+.1f" % (
                  grows(gap), gap, h[MORE], low, "" if here else " of the processor (stage 209)", GROWS, FLAT,
                  mid[MORE] - lowmid))
    else:
        print("  G: not read (the cell %s is not in the ladder)" % MORE)
    if MORE in args.rungs and WIDER in args.rungs:
        gap = h[WIDER] - h[MORE]
        print("  W: with its width the cell of words %s (%+.1f points at home from 256 to 512 units a half on "
              "356 MB: %.1f %% against %.1f %%; %s against %s weights; %.1f and more is to grow, %.1f and less is "
              "not to); the questions of other people %+.1f" % (
                  grows(gap), gap, h[WIDER], h[MORE], about[WIDER]["weights"] or "?", about[MORE]["weights"] or "?",
                  GROWS, FLAT, mid[WIDER] - mid[MORE]))
    else:
        print("  W: not read (the cells %s and %s are not both in the ladder)" % (MORE, WIDER))
    top = max(args.rungs, key=lambda r: d[r])  # the best cell is named by the dev half, not by the test half
    gap = h[top] - FROZEN["home"]
    print("  T: with the best cell of words the reader answers at home %s the same reader over the frozen net of "
          "11 million weights (%s, %s weights in the cell, the best on the dev half with %.1f %%: %.1f %% on the "
          "test half against %.1f %% of BERT-mini frozen, %+.1f; %.1f and more above is more often, as much below "
          "is less often); against BERT-mini taught whole %+.1f, against the first cell on the processor %+.1f" % (
              "more often than" if gap >= ABOVE else ("less often than" if gap <= -ABOVE else "as often as"), top,
              about[top]["weights"] or "?", d[top], h[top], FROZEN["home"], gap, ABOVE, h[top] - WHOLE["home"],
              h[top] - BASE["home"]))
    print("  B: a larger cell %s (%s keeps %.2f of its home number: %.1f %% in the middle of the five sets of its "
          "%.1f %% at home; %.2f and more is to carry the breadth, %.2f and less is not to); the shares: %s; the "
          "first cell on the processor %.2f, the reference %.2f" % (
              "carries the breadth" if share[top] >= BROAD else (
                  "does not carry the breadth" if share[top] <= NARROW else "carries a little of the breadth"),
              top, share[top], mid[top], h[top], BROAD, NARROW,
              ", ".join("%s %.2f" % (r, share[r]) for r in args.rungs), middle(BASE["five"]) / BASE["home"],
              middle(WRITES["five"]) / WRITES["home"]))
    print("  for reading: F1 at home, the test half: %s" % ", ".join(
        "%s %.1f" % (r, f1["test"][r]) for r in args.rungs))
    print("  for reading: a set by a set against the first cell on the processor: %s" % "; ".join("%s: %s" % (
        r, ", ".join("%s %+.1f" % (NAME[s], f[r][i] - BASE["five"][i]) for i, s in enumerate(FIVE)))
        for r in args.rungs))
    wide = [r for r in args.rungs if about[r]["mb"] == max(about[q]["mb"] for q in args.rungs)]
    if len(wide) >= 2:
        print("  for reading: the cells on the most text (%d MB), at home: %s" % (
            about[wide[0]]["mb"], ", ".join("%s %.1f" % (r, h[r]) for r in sorted(
                wide, key=lambda r: about[r]["hidden"]))))
    first = said.get(FIRST) or base
    if first and (top != FIRST or base):
        who = FIRST if FIRST in args.rungs else "the first cell on the processor"
        for where, keys in (("at home", keys_of("alone", "test", top)),
                            ("the five sets", [u for s in FIVE for u in keys_of(s, "test", top)])):
            if not all(u in first for u in keys):
                continue
            x, y = marks(first, keys)[:, 0], marks(said[top], keys)[:, 0]
            only, lost = int((y * (1 - x)).sum()), int(((1 - y) * x).sum())
            print("  for reading: the best cell against %s, %s, %d questions: both right %d, only %s %d, only the "
                  "first %d (such a split by chance: %.3f)" % (
                      who, where, len(keys), int((x * y).sum()), top, only, lost, chance(only, lost)))


if __name__ == "__main__":
    main()
