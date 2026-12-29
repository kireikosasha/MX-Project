"""Stage 213: the decision.  The device with no net and a ladder of its readers: over what can be said of a word with
nothing taught (its vector counted from the library, its look, its letters, the signs before it -- enc208.py) readers
of the shape of blind, wider and deeper, were taught in the school of SQuAD (floor213.sh), and each answered the
questions of SQuAD alone under their pages (alone8) and the questions of the five other sets of stage 188.  An
answer is scored by the rules of SQuAD against every answer of the list of its question.

    python decide213.py --work WORK --rungs UNITS-LAYERS [UNITS-LAYERS ...] [--library MB] [--trial]

--work     the folder of floor213.sh: gold.json, other/, logs/, rungs/NAME/answers/reader.{alone,o1,o2}.jsonl
--library  MB of the library the dictionary was counted from (the numbers of the processor are of 900)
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

BROAD, NARROW, REPEAT, GROWS, FLAT, DEEP, SHALLOW, NEAR = 0.55, 0.47, 2.0, 1.0, 0.3, 1.5, 0.5, 2.0
FIVE = tuple(short for short, _, _ in SETS)
NAME = {short: name for short, name, _ in SETS}
# the numbers of the processor, the test parts, the exact match: at home; the five sets in the order of FIVE
FLOOR = dict(what="on the processor: the same dictionary and the reader of 128 units, 1 layer (stage 208)",
             weights=340722, home=55.8, five=(42.7, 31.4, 6.8, 18.1, 29.0))
KNOWN = (
    dict(what="the device with the cell: the frozen cell dm-256 and blind (stages 177, 188)", weights=1364441 + 340722,
         home=56.1, five=(39.2, 28.9, 6.1, 18.6, 28.0)),
    dict(what="BERT-tiny frozen and the reader (stage 205)", weights=4369408 + 340722, home=58.1,
         five=(41.0, 30.1, 6.2, 19.2, 25.1)),
    dict(what="BERT-mini frozen and the reader (stage 207)", weights=11104768 + 340722, home=61.47,
         five=(44.37, 35.48, 9.89, 22.67, 26.77)),
    dict(what="BERT-mini taught whole in the same school (stages 184, 200)", weights=11105282, home=63.0,
         five=(46.6, 36.2, 9.8, 30.1, 31.6)),
    dict(what="GPT-2 small taught whole in the same school, it writes its answer (stages 165, 188)",
         weights=124439808, home=54.2, five=(57.3, 27.5, 12.2, 33.6, 33.0)),
)
FROZEN = KNOWN[2]  # the frozen net the best reader is set against (rule T)


def chance(a, b):
    """How often a split at least as uneven as a against b comes by chance when both sides are equally likely
    (whole numbers all the way: the split of thousands of questions does not fit a float)."""
    n, k = a + b, min(a, b)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def middle(five):
    return float(np.mean(five))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--rungs", nargs="+", required=True)
    ap.add_argument("--library", type=int, default=900)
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
        assert re.fullmatch(r"\d+-\d+", rung), "a reader is UNITS-LAYERS, not %s" % rung
        said[rung] = {}
        for text in ("alone", "o1", "o2"):
            for a in rows(os.path.join(W, "rungs", rung, "answers", "reader.%s.jsonl" % text)):
                assert a["uuid"] not in said[rung]
                said[rung][a["uuid"]] = a
        units, layers = (int(v) for v in rung.split("-"))
        about[rung] = dict(units=units, layers=layers, weights=0, taught="", seconds=0)
        log = os.path.join(W, "logs", "teach-%s.log" % rung)
        if os.path.exists(log):
            with open(log) as fh:
                lines = fh.read().split("\n")
            found = re.search(r"a third reader of (\d+) weights \(both ways, (\d+) units, (\d+) layer", "\n".join(lines))
            if found:
                assert (int(found.group(2)), int(found.group(3))) == (units, layers), (rung, found.groups())
                about[rung]["weights"] = int(found.group(1))
            done = next((x for x in lines if "teach done" in x), "")
            took = re.search(r"\((\d+) s\)\s*$", done)
            about[rung]["seconds"] = int(took.group(1)) if took else 0
            about[rung]["taught"] = " ".join(
                s for s in (next((re.sub(r".*teach on (\S+) .*", r"taught on \1", x) for x in lines
                                  if "SPAN177 teach on" in x), ""),
                            re.sub(r".*kept (epoch \d+ of \d+).*", r"kept \1", done) if done else "") if s)

    def keys_of(cond, part, rung):
        keys = sorted(u for u, p in probes.items() if p["cond"] == cond and p["part"] == part)
        if args.trial:
            keys = [u for u in keys if u in said[rung]]
        else:
            assert all(u in said[rung] for u in keys), "%s has not answered all of %s, %s" % (rung, cond, part)
        return keys

    def marks(rung, keys):
        return np.array([scores_of(said[rung][u]["answer"], gold[u]) for u in keys]).reshape(-1, 2)

    print("Stage 213: the device with no net and a ladder of its readers -- a library, a dictionary counted from "
          "its first %d MB, and a reader of the shape of blind, wider and deeper, taught in the school of SQuAD; "
          "nothing else is taught" % args.library)
    print()
    for rung in args.rungs:
        a = about[rung]
        print("  %-8s a reader of %s weights: %d units both ways, %d layer%s; %s%s" % (
            rung + ":", a["weights"] or "?", a["units"], a["layers"], "" if a["layers"] == 1 else "s",
            a["taught"] or "?", ", %d minutes of school" % round(a["seconds"] / 60) if a["seconds"] else ""))
    print()
    home, five, f1 = {}, {}, {}
    for part in parts:
        home[part], five[part], f1[part] = {}, {}, {}
        print("  the %s part, the exact match (at home also F1); the five other sets; their middle; what the reader "
              "keeps of its home number:" % part)
        print("    %-8s %14s   %s   %6s  %5s" % (
            "", "at home", "  ".join("%6s" % s for s in FIVE), "middle", "keeps"))
        for rung in args.rungs:
            keys = keys_of("alone", part, rung)
            got = marks(rung, keys) if keys else np.zeros((0, 2))
            home[part][rung], f1[part][rung] = pct(got[:, 0]), pct(got[:, 1])
            line, vals = [], []
            for short in FIVE:
                keys = keys_of(short, part, rung)
                if keys:
                    vals.append(pct(marks(rung, keys)[:, 0]))
                    line.append("%6.1f" % vals[-1])
                else:
                    line.append("%6s" % "-")
            whole = len(vals) == len(FIVE)
            five[part][rung] = tuple(vals) if whole else None
            mid = middle(vals) if vals else float("nan")
            print("    %-8s %5.1f / %5.1f   %s   %6.1f%s %5s" % (
                rung + ":", home[part][rung], f1[part][rung], "  ".join(line), mid, " " if whole else "*",
                "%.2f" % (mid / home[part][rung]) if home[part][rung] > 0 else "-"))
        if part == "test":
            for ref in (FLOOR,) + KNOWN:
                print("    %-8s %5.1f           %s   %6.1f  %5.2f   %s, %d weights" % (
                    "", ref["home"], "  ".join("%6.1f" % v for v in ref["five"]), middle(ref["five"]),
                    middle(ref["five"]) / ref["home"], ref["what"], ref["weights"]))
        print()
    if args.trial:
        print("  a trial: the first bytes of the texts, a few blocks of the school, the dev parts only (* the middle "
              "of the sets that have questions there); no rule is read")
        return
    h, f, d = home["test"], five["test"], home["dev"]
    mid = {rung: middle(f[rung]) for rung in args.rungs}
    share = {rung: mid[rung] / h[rung] for rung in args.rungs}
    if "128-1" in args.rungs and args.library == 900:
        gaps = (h["128-1"] - FLOOR["home"], mid["128-1"] - middle(FLOOR["five"]))
        print("  H: the numbers of the processor %s (the reader of 128 units, 1 layer: at home %.1f %% against "
              "%.1f %% on the processor, %+.1f; in the middle of the five sets %.1f %% against %.1f %%, %+.1f; the "
              "threshold is %.1f)" % ("are repeated" if max(abs(g) for g in gaps) <= REPEAT else "are not repeated",
                                      h["128-1"], FLOOR["home"], gaps[0], mid["128-1"], middle(FLOOR["five"]),
                                      gaps[1], REPEAT))
    else:
        print("  H: not read (the reader of 128 units, 1 layer is not here, or the dictionary is not of 900 MB)")
    flat = [rung for rung in args.rungs if about[rung]["layers"] == 1 and about[rung]["weights"]]
    if len(flat) >= 2:
        lo, hi = min(flat, key=lambda r: about[r]["weights"]), max(flat, key=lambda r: about[r]["weights"])
        steps = math.log2(about[hi]["weights"] / about[lo]["weights"])
        step = (h[hi] - h[lo]) / steps
        print("  S: with its size the reader %s (%+.2f points at home a doubling of its weights: %s, %d weights, "
              "%.1f %%; %s, %d weights, %.1f %%; %.1f doublings apart; %.1f and more is to grow, %.1f and less is "
              "not to); the readers of one layer: %s; the questions of other people %+.2f a doubling" % (
                  "grows" if step >= GROWS else ("does not grow" if step <= FLAT else "grows a little"), step,
                  lo, about[lo]["weights"], h[lo], hi, about[hi]["weights"], h[hi], steps, GROWS, FLAT,
                  ", ".join("%s %.1f" % (r, h[r]) for r in sorted(flat, key=lambda r: about[r]["weights"])),
                  (mid[hi] - mid[lo]) / steps))
    else:
        print("  S: not read (fewer than two readers of one layer)")
    deep = {}
    for rung in args.rungs:
        deep.setdefault(about[rung]["units"], {})[about[rung]["layers"]] = rung
    wide = [u for u, by in deep.items() if 1 in by and len(by) >= 2]
    if wide:
        u = max(wide)
        best = max((r for layers, r in deep[u].items() if layers > 1), key=lambda r: h[r])
        gap = h[best] - h[deep[u][1]]
        print("  D: the reader %s (%+.1f points at home from one layer to %d at %d units: %s; %.1f and more is to "
              "need it, %.1f and less is not to); the questions of other people %+.1f" % (
                  "needs the depth" if gap >= DEEP else ("needs no depth" if gap <= SHALLOW else
                                                         "needs the depth a little"),
                  gap, about[best]["layers"], u, ", ".join("%s %.1f" % (deep[u][k], h[deep[u][k]])
                                                           for k in sorted(deep[u])),
                  DEEP, SHALLOW, mid[best] - mid[deep[u][1]]))
    else:
        print("  D: not read (no width has a reader of one layer and a deeper one)")
    top = max(args.rungs, key=lambda r: d[r])  # the best reader is named by the dev half, not by the test half
    gap = h[top] - FROZEN["home"]
    print("  T: with no net the best reader %s the frozen net of 11 million weights under the reader of the device "
          "(%s, %s weights, the best on the dev half with %.1f %%: at home %.1f %% on the test half against %.1f %% "
          "of BERT-mini frozen, %+.1f; within %.1f points is to reach it); against BERT-mini taught whole %+.1f, "
          "against the reader of 128 units %s" % (
              "reaches" if gap >= -NEAR else "does not reach", top, about[top]["weights"] or "?", d[top], h[top],
              FROZEN["home"], gap, NEAR, h[top] - KNOWN[3]["home"],
              "%+.1f" % (h[top] - h["128-1"]) if "128-1" in args.rungs else "%+.1f (of the processor)" % (
                  h[top] - FLOOR["home"])))
    print("  B: a larger reader %s (%s keeps %.2f of its home number: %.1f %% in the middle of the five sets of its "
          "%.1f %% at home; %.2f and more is to carry the breadth, %.2f and less is not to); the shares: %s; the "
          "reader of the processor %.2f, the reference %.2f" % (
              "carries the breadth" if share[top] >= BROAD else (
                  "does not carry the breadth" if share[top] <= NARROW else "carries a little of the breadth"),
              top, share[top], mid[top], h[top], BROAD, NARROW,
              ", ".join("%s %.2f" % (r, share[r]) for r in args.rungs), middle(FLOOR["five"]) / FLOOR["home"],
              middle(KNOWN[4]["five"]) / KNOWN[4]["home"]))
    print("  for reading: F1 at home, the test half: %s" % ", ".join(
        "%s %.1f" % (r, f1["test"][r]) for r in args.rungs))
    print("  for reading: a set by a set against the reader of the processor: %s" % "; ".join("%s: %s" % (
        r, ", ".join("%s %+.1f" % (NAME[s], f[r][i] - FLOOR["five"][i]) for i, s in enumerate(FIVE)))
        for r in args.rungs))
    if len(args.rungs) >= 2 and top != args.rungs[0]:
        a, b = args.rungs[0], top
        for where, keys in (("at home", keys_of("alone", "test", a)),
                            ("the five sets", [u for s in FIVE for u in keys_of(s, "test", a)])):
            x, y = marks(a, keys)[:, 0], marks(b, keys)[:, 0]
            only, lost = int((y * (1 - x)).sum()), int(((1 - y) * x).sum())
            print("  for reading: the best reader against the first, %s, %d questions: both right %d, only %s %d, "
                  "only %s %d (such a split by chance: %.3f)" % (
                      where, len(keys), int((x * y).sum()), b, only, a, lost, chance(only, lost)))


if __name__ == "__main__":
    main()
