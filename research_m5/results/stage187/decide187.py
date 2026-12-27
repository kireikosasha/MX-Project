"""Stage 187, the notebook of the device without pointers: the answers of the readers by the rules of SQuAD next to
the numbers of the processor, and the rules of README.

    python decide187.py --data WORK --keep CELL.keep --readers free [deepfree widefree longfree]
                        [--edit WORK/texts/edit-probes.jsonl] [--trial]

WORK is the folder of device187.sh: answers/READER.TEXT.jsonl (TEXT: alone -- the question alone under its page,
sole -- under the page a search found first, edit -- under its page edited), gold.json, logs/teach-READER.log.
--trial: only the dev half is read, no rule is decided.
"""
import argparse
import json
import math
import os
import re
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage175"))
from span175 import scores_of  # noqa: E402

REPEATS, HELPS, FOLLOW, HALF = 2.0, 2.0, 0.85, 0.60
CELL = "enwik8__rotate124-foreign-s256-depth2-dm-256-e33.keep"  # the cell of the device
# the processor: blind over dm-256 (stages 177 and 179), the exact match and F1
SEEN = {("dev", "alone"): (57.0, 65.5), ("dev", "sole"): (42.7, 49.2),
        ("test", "alone"): (56.1, 65.4), ("test", "sole"): (43.5, 51.6)}
# GPT-2 small (124.4 M weights) taught in the same school, writing by itself (stage 176), the test half
REFERENCE = {"alone": (54.2, 66.0), "sole": (40.4, 50.2)}
# the edited pages on the processor (stage 183): the exact match with the string on the page
EDITED = dict(blind=(45.7, 43.0, 48.5), gpt=(44.9, 31.5, 37.1))
TEXTS = (("alone", "the question alone under its page"), ("sole", "the question alone under the page a search found"))
CONDS = (("plain", "the paragraph as it is"), ("swap", "the answer of another question stands where the answer stood"),
         ("made", "a made-up string stands there"))
BIGGER = ("deepfree", "widefree", "longfree")


def pct(v):
    return 100.0 * float(np.mean(v)) if len(v) else float("nan")


def chance(a, b):
    """How often a split at least as uneven as a against b comes by chance when both sides are equally likely."""
    n, k = a + b, min(a, b)
    if n == 0:
        return 1.0
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n)


def rows(path):
    with open(path) as fh:
        return [json.loads(line) for line in fh]


def marks(said, gold, keys):
    m = np.array([scores_of(said[k], gold[k]) for k in keys], dtype=np.float64).reshape(-1, 2)
    return m[:, 0], m[:, 1]


def found(pattern, path, default=None):
    if not os.path.exists(path):
        return default
    with open(path, errors="replace") as fh:
        got = re.findall(pattern, fh.read())
    return got[-1] if got else default


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--keep", required=True)
    ap.add_argument("--readers", nargs="+", required=True)
    ap.add_argument("--edit", help="edit-probes.jsonl: the edited pages were read")
    ap.add_argument("--trial", action="store_true")
    args = ap.parse_args()
    with open(os.path.join(args.data, "gold.json")) as fh:
        gold = json.load(fh)
    k = torch.load(args.keep, weights_only=True, map_location="cpu")
    cell = sum(v.numel() for v in k["model"].values() if v.is_floating_point())
    own = os.path.basename(args.keep) == CELL
    print("Stage 187: the device without pointers, made from public files -- a cell and a reader over its states")
    print()
    print("  the cell: %s, %d weights, its state is %d wide%s" % (
        os.path.basename(args.keep), cell, k["hidden"],
        "" if own else " -- not the cell of the device: the numbers of the processor below are those of dm-256"))
    weights = {}
    for r in args.readers:
        log = os.path.join(args.data, "logs", "teach-%s.log" % r)
        weights[r] = int(found(r"a third reader of (\d+) weights", log, 0))
        print("    %-9s a reader of %d weights (kept epoch %s; %s), the device %d weights" % (
            r + ":", weights[r], found(r"teach done: kept epoch (\d+ of \d+)", log, "?"),
            "taught on " + found(r"SPAN177 teach on (\S+)", log, "?"), cell + weights[r]))
    em = {}
    right = {}
    for part, title in (("dev", "the dev half (the epoch of a reader is chosen on the questions alone here)"),
                        ("test", "the test half")):
        if args.trial and part == "test":
            continue
        print()
        print("  %s, the exact match / F1:" % title)
        for text, what in TEXTS:
            path = os.path.join(args.data, "answers", "%s.%s.jsonl" % (args.readers[0], text))
            if not os.path.exists(path):
                continue
            said = {}
            for r in args.readers:
                got = [a for a in rows(os.path.join(args.data, "answers", "%s.%s.jsonl" % (r, text)))
                       if a["part"] == part]
                said[r] = {str(a["uuid"]): str(a["answer"]) for a in got}
                assert len(said[r]) == len(got), "a question is answered twice"
            keys = sorted(set.intersection(*(set(s) for s in said.values())))
            assert keys and all(len(s) == len(keys) for s in said.values()), "the answers of %s, %s" % (text, part)
            print("    %s, %d questions:" % (what, len(keys)))
            for r in args.readers:
                e, f = marks(said[r], gold, keys)
                em[part, text, r], right[part, text, r] = pct(e), e
                print("      %-9s %5.1f / %5.1f" % (r + ":", pct(e), pct(f)))
            line = "      on the processor (the cell dm-256): the device %.1f / %.1f" % SEEN[part, text]
            if part == "test":
                line += "; GPT-2 small (124.4 M weights), writing by itself, %.1f / %.1f" % REFERENCE[text]
            print(line)
    print()
    if args.trial:
        print("  a trial: the test half is not read, no rule is decided")
        return
    # the reader taken: the best on the dev half of the questions alone
    taken = max(args.readers, key=lambda r: (em["dev", "alone", r], -args.readers.index(r)))
    print("  the reader taken is %s (the best on the dev half of the questions alone): the test half %s" % (
        taken, ", ".join("%s %.1f %%" % (t, em["test", t, taken]) for t, _ in TEXTS if ("test", t, taken) in em)))
    if "free" in args.readers and own:
        seen = [(t, em["test", t, "free"]) for t, _ in TEXTS if ("test", t, "free") in em]
        print("  H: the numbers of the processor are %s (free on the test half: %s; the threshold is %.1f points)" % (
            "repeated" if all(abs(m - SEEN["test", t][0]) <= REPEATS for t, m in seen) else "not repeated",
            ", ".join("%s %.1f %% against %.1f %%" % (t, m, SEEN["test", t][0]) for t, m in seen), REPEATS))
    elif "free" in args.readers:
        print("  H is not read: the cell is not the cell of the device")
    else:
        print("  H is not read: free is not taught")
    bigger = [r for r in args.readers if r in BIGGER]
    if "free" in args.readers and bigger:
        best = max(bigger, key=lambda r: em["dev", "alone", r])
        d = em["dev", "alone", best] - em["dev", "alone", "free"]
        a, b = right["test", "alone", best], right["test", "alone", "free"]
        print("  K: a bigger reader %s (%s against free: %+.1f points of the exact match on the dev half of the "
              "questions alone, %+.1f on the test half; the threshold is %.1f); the test half: both right %d, only "
              "%s %d, only free %d (such a split by chance: %.3f)" % (
                  "helps" if d >= HELPS else ("hinders" if d <= -HELPS else "changes little"), best, d,
                  em["test", "alone", best] - em["test", "alone", "free"], HELPS, int((a * b).sum()), best,
                  int((a * (1 - b)).sum()), int(((1 - a) * b).sum()),
                  chance(int((a * (1 - b)).sum()), int(((1 - a) * b).sum()))))
    else:
        print("  K is not read: no bigger reader is taught (they are taught on a graphics card)")
    if args.edit:
        probes = rows(args.edit)
        want = {(str(p["uuid"]), p["cond"]): [p["obj"]] for p in probes}
        print()
        print("  the page edited (%d questions of the test half, each on its page three times), the exact match with "
              "the string that stands on the page:" % (len(probes) // len(CONDS)))
        kept = {}
        for r in dict.fromkeys(["free", taken] if "free" in args.readers else [taken]):
            said = {(str(a["uuid"]), a["cond"]): str(a["answer"])
                    for a in rows(os.path.join(args.data, "answers", "%s.edit.jsonl" % r))}
            got = {}
            for cond, _ in CONDS:
                keys = sorted(key for key in want if key[1] == cond and key in said)
                assert keys, "no answers on the pages %s" % cond
                got[cond] = pct(marks(said, want, keys)[0])
            kept[r] = (got["swap"] / max(got["plain"], 1e-9), got["made"] / max(got["plain"], 1e-9))
            print("    %-9s %s; the swapped page keeps %.2f of the page as it is, the made-up string %.2f" % (
                r + ":", ", ".join("%s %.1f %%" % (c, got[c]) for c, _ in CONDS), kept[r][0], kept[r][1]))
        print("    on the processor (stage 183): the device %.1f %%, %.1f %%, %.1f %% (keeps %.2f and %.2f); GPT-2 "
              "small %.1f %%, %.1f %%, %.1f %% (keeps %.2f and %.2f)" % (
                  EDITED["blind"] + (EDITED["blind"][1] / EDITED["blind"][0], EDITED["blind"][2] / EDITED["blind"][0])
                  + EDITED["gpt"] + (EDITED["gpt"][1] / EDITED["gpt"][0], EDITED["gpt"][2] / EDITED["gpt"][0])))
        for cond, what in CONDS:
            print("      %-5s %s" % (cond, what))
        s = kept[taken][0]
        print("  A: the device (%s) %s (the swapped page keeps %.2f of the exact match of the page as it is; %.2f and "
              "more is to follow, less than %.2f is not to)" % (
                  taken, "follows the page" if s >= FOLLOW else (
                      "does not follow the page" if s < HALF else "follows the page by half"), s, FOLLOW, HALF))
    else:
        print("  A is not read: the edited pages are not read")


if __name__ == "__main__":
    main()
