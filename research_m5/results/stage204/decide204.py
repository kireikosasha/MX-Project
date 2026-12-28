"""Stage 204: the decision.  The device is a frozen cell and a reader over its states.  Three cells of one recipe
(the byte LSTM and the second LSTM of one width, 33 epochs, the same memory of the library) carry a reader of one
shape taught in one school of SQuAD:

    dm-256   the cell of the device and blind (stage 177)
    dm-128   a cell of stage 129 and the reader stage 186 taught over it
    dm-64    the same, twice narrower

Each answers the questions of SQuAD alone under their pages (alone8) and the questions of the five other sets of
stage 188 (other8-1, other8-2).  An answer is scored by the rules of SQuAD against every answer of the list of its
question.

    python decide204.py --answers data/answers --narrow ANSWERS186 --wide ANSWERS199 --logs logs
                        --wide-logs LOGS203 --probes other-probes-1.jsonl other-probes-2.jsonl
                        --gold-other gold.json --gold gold.json [--trial]

--answers   the folder with c128.o1.jsonl, c128.o2.jsonl, c64.o1.jsonl, c64.o2.jsonl (this stage)
--narrow    the folder with c128.alone.jsonl and c64.alone.jsonl (stage 186)
--wide      the folder with blind.alone.jsonl, blind.o1.jsonl, blind.o2.jsonl (the device over dm-256)
--logs      the logs of the states of the narrow cells on the two texts (the bits of a cell on a text)
--wide-logs the logs of the states of dm-256 on the same texts (stage 203)
--trial     the dev parts only; no rule is read
"""
import argparse
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage188"))
sys.path.insert(0, os.path.join(HERE, "..", "stage199"))
from decide188 import SETS, chance, pct, rows, scores_of  # noqa: E402  (it puts stage 175 on the path)
from kinds199 import thing  # noqa: E402

LIFTS, NOTHING, SHARE = 1.5, 0.5, 0.05
WIDTHS = (64, 128, 256)
WHO = {64: "c64", 128: "c128", 256: "blind"}
CELL = {64: 251801, 128: 516185, 256: 1364441}      # the weights of a cell (stages 129 and 123)
READER = {64: 303858, 128: 316146, 256: 340722}     # the weights of the reader over it (stages 186 and 177)
NAME = {short: name for short, name, _ in SETS}
FIVE = tuple(short for short, _, _ in SETS)
REFERENCE = dict(re=57.3, nq=27.5, drop=12.2, hotpot=33.6, bio=33.0)  # GPT-2 small of stage 165, the test part
HOME_REFERENCE = 54.2


def middle(em):
    return float(np.mean([em[s] for s in FIVE]))


def bits(folder, stem):
    """The bits a byte costs the cell on a text, as states144.py says them; None when the log is not there."""
    path = os.path.join(folder, stem) if folder else ""
    if not path or not os.path.exists(path):
        return None
    with open(path) as fh:
        m = re.search(r"STATES144 .*? read by the cell at ([0-9.]+) bits", fh.read())
    return float(m.group(1)) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True)
    ap.add_argument("--narrow", required=True)
    ap.add_argument("--wide", required=True)
    ap.add_argument("--logs", default="")
    ap.add_argument("--wide-logs", default="")
    ap.add_argument("--probes", nargs="+", required=True, help="the probes of the two texts of stage 188")
    ap.add_argument("--gold-other", required=True, help="the answers of the five sets (text188.py)")
    ap.add_argument("--gold", required=True, help="the answers people gave to the questions of SQuAD (gold175.py)")
    ap.add_argument("--trial", action="store_true")
    args = ap.parse_args()
    with open(args.gold) as fh:
        gold = json.load(fh)
    with open(args.gold_other) as fh:
        gold.update(json.load(fh))
    probes = {}
    for path in args.probes:
        for p in rows(path):
            assert p["uuid"] not in probes
            probes[p["uuid"]] = p
    parts = ("dev",) if args.trial else ("dev", "test")
    said = {}
    for w in WIDTHS:
        said[w] = {}
        for text in ("alone", "o1", "o2"):
            folder = args.wide if w == 256 else (args.narrow if text == "alone" else args.answers)
            for a in rows(os.path.join(folder, "%s.%s.jsonl" % (WHO[w], text))):
                assert a["uuid"] not in said[w]
                said[w][a["uuid"]] = a

    def marks(w, keys):
        return np.array([scores_of(said[w][u]["answer"], gold[u]) for u in keys]).reshape(-1, 2)

    def split(got, a, b):
        x, y = got[a][:, 0], got[b][:, 0]
        only, lost = int((x * (1 - y)).sum()), int(((1 - x) * y).sum())
        return "dm-%d against dm-%d: both right %d, only dm-%d %d, only dm-%d %d (such a split by chance: %.3f)" % (
            a, b, int((x * y).sum()), a, only, b, lost, chance(only, lost))

    print("Stage 204: the breadth of the device by the width of its cell -- three cells of one recipe, a reader of "
          "one shape over each, one school of SQuAD; the questions of SQuAD and of five other sets")
    print()
    for w in WIDTHS:
        print("  dm-%-4d the cell %d weights, the reader %d, the device %d" % (
            w, CELL[w], READER[w], CELL[w] + READER[w]))
    cost = {}
    for w in WIDTHS:
        cost[w] = [bits(args.wide_logs, "states-%s.log" % t) if w == 256 else
                   bits(args.logs, "states-c%d-%s.log" % (w, t)) for t in ("o1", "o2")]
    if all(b is not None for w in WIDTHS for b in cost[w]):
        print("  a byte of the two texts of the other sets costs the cell: %s bits" % "; ".join(
            "dm-%d %.4f and %.4f" % (w, cost[w][0], cost[w][1]) for w in WIDTHS))
    print()

    print("  at home (the questions of SQuAD alone under their pages), the exact match / F1:")
    alone = {}
    for part in parts:
        keys = sorted(u for u, a in said[256].items() if a["cond"] == "alone" and a["part"] == part)
        assert keys, "no answer of the %s half of alone8" % part
        for w in WIDTHS:
            assert all(u in said[w] for u in keys), "dm-%d has not answered all of alone8, %s" % (w, part)
        got = {w: marks(w, keys) for w in WIDTHS}
        alone[part] = {w: pct(got[w][:, 0]) for w in WIDTHS}
        print("    the %s half, %d questions: %s; %s" % (part, len(keys), "; ".join(
            "dm-%d %.1f / %.1f" % (w, pct(got[w][:, 0]), pct(got[w][:, 1])) for w in WIDTHS), split(got, 256, 64)))
    print()
    em, kind = {}, {}
    for part in parts:
        em[part] = {w: {} for w in WIDTHS}
        kind[part] = {w: {} for w in WIDTHS}
        print("  the questions of other people, the %s part, the exact match / F1:" % part)
        for short, name, _ in SETS:
            keys = sorted(u for u, p in probes.items() if p["cond"] == short and p["part"] == part)
            for w in WIDTHS:
                assert all(u in said[w] for u in keys), "dm-%d has not answered all of %s, %s" % (w, short, part)
            got = {w: marks(w, keys) for w in WIDTHS}
            for w in WIDTHS:
                em[part][w][short] = pct(got[w][:, 0])
                kind[part][w][short] = pct([thing(said[w][u]["answer"]) == thing(gold[u][0]) for u in keys])
            print("    %-22s %4d questions: %s; %s" % (name + ":", len(keys), "; ".join(
                "dm-%d %5.1f / %5.1f" % (w, pct(got[w][:, 0]), pct(got[w][:, 1])) for w in WIDTHS),
                split(got, 256, 64)))
        print("    in the middle of the five sets: %s" % "; ".join(
            "dm-%d %.1f" % (w, middle(em[part][w])) for w in WIDTHS))
        print("    of what it answers at home (the %s half) a device keeps on the five sets: %s" % (part, "; ".join(
            "dm-%d %.2f" % (w, middle(em[part][w]) / alone[part][w]) for w in WIDTHS)))
        print("    the answer is a thing of the kind of the answer people gave (a number, a name, a common word), "
              "per cent of the questions: %s" % "; ".join("%s: %s" % (NAME[s], ", ".join(
                  "dm-%d %.1f" % (w, kind[part][w][s]) for w in WIDTHS)) for s in FIVE))
        print()
    if args.trial:
        print("  a trial: only the dev parts are read; no rule is read")
        return
    t, home = em["test"], alone["test"]
    mid = {w: middle(t[w]) for w in WIDTHS}
    share = {w: mid[w] / home[w] for w in WIDTHS}
    step = (mid[256] - mid[64]) / 2.0
    print("  B: the width of the cell %s (the middle of the five sets, the test part: dm-64 %.1f %%, dm-128 %.1f %%, "
          "dm-256 %.1f %%; %+.1f points for a doubling of the width, half of what stands between dm-256 and dm-64; "
          "%.1f and more is to lift, %.1f and less is not to)" % (
              "lifts the reading of the questions of other people" if step >= LIFTS else (
                  "does not lift the reading of the questions of other people" if step <= NOTHING else
                  "lifts the reading of the questions of other people a little"),
              mid[64], mid[128], mid[256], step, LIFTS, NOTHING))
    more = share[256] - share[64]
    print("  K: with the width of the cell the share of its home answers the device keeps on the questions of other "
          "people %s (dm-64 %.2f, dm-128 %.2f, dm-256 %.2f: %+.2f from dm-64 to dm-256; the threshold is %.2f; at "
          "home, the test half: %.1f %%, %.1f %%, %.1f %%)" % (
              "grows" if more >= SHARE else ("falls" if more <= -SHARE else "does not change"),
              share[64], share[128], share[256], more, SHARE, home[64], home[128], home[256]))
    print("  for reading: a doubling of the width, a set by a set (half of what stands between dm-256 and dm-64): "
          "%s; at home %+.1f" % (", ".join("%s %+.1f" % (NAME[s], (t[256][s] - t[64][s]) / 2.0) for s in FIVE),
                                 (home[256] - home[64]) / 2.0))
    print("  for reading: the two steps apart, the middle of the five sets: from dm-64 to dm-128 %+.1f, from dm-128 "
          "to dm-256 %+.1f; at home %+.1f and %+.1f" % (
              mid[128] - mid[64], mid[256] - mid[128], home[128] - home[64], home[256] - home[128]))
    line = mid[256] + (mid[256] - mid[128])
    print("  for reading: the line through the two wider cells, carried on (a guess, there is no such cell): the "
          "middle of the five sets %.1f %% at dm-512 and %.1f %% at dm-1024; at home %.1f %% and %.1f %%" % (
              line, line + (mid[256] - mid[128]), home[256] + (home[256] - home[128]),
              home[256] + 2 * (home[256] - home[128])))
    print("  for reading: the reference of stage 188 (GPT-2 small taught on SQuAD only, 124 million weights) keeps "
          "%.2f of its %.1f %% at home: %s, %.1f in the middle" % (
              middle(REFERENCE) / HOME_REFERENCE, HOME_REFERENCE,
              ", ".join("%s %.1f" % (NAME[s], REFERENCE[s]) for s in FIVE), middle(REFERENCE)))


if __name__ == "__main__":
    main()
