"""Stage 200: the decision.  The two small BERTs stage 184 taught on the questions of the school of the device
(Turc et al., 2019: 4.37 and 11.1 million weights, pre-trained on about 3.3 billion words) read the five other sets
of stage 188 -- the same texts, a question alone under its paragraph -- and nothing is taught.  Next to them stand
the answers stage 188 kept: the device (the cell that has read 100 MB and the reader blind) and GPT-2 small.  What is
asked: does a reader of the weight of the device that has read much before its school keep more of its home number on
the questions of other people than the device does?

    python decide200.py --bert data --home ../stage184/data --device ../stage188/data/answers
                        --reference ../stage188/data --device-home ../stage177/data/answers/blind.alone.jsonl
                        --reference-home ../stage176/data/gpt176.alone.jsonl
                        --probes ../stage188/data/other-probes-1.jsonl ../stage188/data/other-probes-2.jsonl
                        --gold-other ../stage188/data/gold.json --gold ../stage175/data/gold.json [--trial]

--trial: the small BERTs have read a few questions of the dev part only; no rule is read.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage188"))
from decide188 import SETS, chance, pct, rows, scores_of  # noqa: E402

KEEPS, NOT, SAME = 0.55, 0.47, 3.0
WHO = (("device", "the device (the cell and the reader blind)", 1364441 + 340722),
       ("tiny", "BERT-tiny of stage 184", 4369666),
       ("mini", "BERT-mini of stage 184", 11105282),
       ("reference", "GPT-2 small of stage 165, writes by itself", 124439808))
WAS = dict(device=(56.1, 24.2), reference=(54.2, 32.7))  # README: at home and in the middle of the five sets
WIKI = ("re", "nq", "drop", "hotpot")


def said_of(folder, stem, count):
    out = {}
    for n in range(1, count + 1):
        for a in rows(os.path.join(folder, "%s.o%d.jsonl" % (stem, n))):
            assert a["uuid"] not in out, "an answer is given twice"
            out[a["uuid"]] = a
    return out


def home_of(path, gold):
    """The exact match on the test half of the questions people asked, each alone under its own page."""
    kept = [a for a in rows(path) if a["part"] == "test"]
    return len(kept), pct([scores_of(a["answer"], gold[a["uuid"]])[0] for a in kept])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bert", required=True, help="the folder with bert184.{tiny,mini}.o{1,2}.jsonl")
    ap.add_argument("--home", required=True, help="the folder of stage 184 with bert184.{tiny,mini}.alone.jsonl")
    ap.add_argument("--device", required=True, help="the folder with blind.o1.jsonl and blind.o2.jsonl")
    ap.add_argument("--reference", required=True, help="the folder with gpt176.o1.jsonl and gpt176.o2.jsonl")
    ap.add_argument("--device-home", required=True)
    ap.add_argument("--reference-home", required=True)
    ap.add_argument("--probes", nargs="+", required=True)
    ap.add_argument("--gold-other", required=True, help="every answer of the lists of the five sets")
    ap.add_argument("--gold", required=True, help="every answer people gave at home (gold.json of stage 175)")
    ap.add_argument("--trial", action="store_true")
    args = ap.parse_args()
    with open(args.gold_other) as fh:
        gold = json.load(fh)
    with open(args.gold) as fh:
        gold_home = json.load(fh)
    probes = {}
    for path in args.probes:
        for p in rows(path):
            assert p["uuid"] not in probes
            probes[p["uuid"]] = p
    count = len(args.probes)
    said = dict(device=said_of(args.device, "blind", count), reference=said_of(args.reference, "gpt176", count),
                tiny=said_of(args.bert, "bert184.tiny", count), mini=said_of(args.bert, "bert184.mini", count))
    for who in said:
        assert all(probes[u]["cond"] == a["cond"] for u, a in said[who].items()), "%s: another text" % who
    home = dict(device=home_of(args.device_home, gold_home), reference=home_of(args.reference_home, gold_home),
                tiny=home_of(os.path.join(args.home, "bert184.tiny.alone.jsonl"), gold_home),
                mini=home_of(os.path.join(args.home, "bert184.mini.alone.jsonl"), gold_home))
    print("Stage 200: the breadth of a small reader that has read much -- the small BERTs of stage 184 read the five "
          "other sets of stage 188; nothing is taught")
    print()
    for who, name, weights in WHO:
        print("  %-9s %s, %d weights; at home (the test half of SQuAD, the question alone under its page, %d "
              "questions): %.1f %% of the exact match" % (who + ":", name, weights, home[who][0], home[who][1]))
    em = {}
    for part in ("dev", "test"):
        if args.trial and part == "test":
            continue
        em[part] = {}
        print()
        print("  the %s part, the exact match / F1 of the device, BERT-tiny, BERT-mini, the reference; then the "
              "pairs of BERT-tiny and the device:" % part)
        for short, name, _ in SETS:
            keys = sorted(u for u, p in probes.items() if p["cond"] == short and p["part"] == part)
            if args.trial:
                keys = [u for u in keys if all(u in said[w] for w, _, _ in WHO)]
                if not keys:
                    continue
            for who, _, _ in WHO:
                assert all(u in said[who] for u in keys), "%s has not answered all of %s, %s" % (who, short, part)
            sc = {who: np.array([scores_of(said[who][u]["answer"], gold[u]) for u in keys]).reshape(-1, 2)
                  for who, _, _ in WHO}
            em[part][short] = {who: (pct(sc[who][:, 0]), pct(sc[who][:, 1])) for who, _, _ in WHO}
            t, d = sc["tiny"][:, 0], sc["device"][:, 0]
            a, b = int((t * (1 - d)).sum()), int(((1 - t) * d).sum())
            print("    %-22s %4d questions: %s; both right %d, only BERT-tiny %d, only the device %d (such a split "
                  "by chance: %.3f)" % (name + ":", len(keys), "   ".join(
                      "%5.1f / %5.1f" % em[part][short][who] for who, _, _ in WHO), int((t * d).sum()), a, b,
                      chance(a, b)))
    print()
    if args.trial:
        print("  a trial: the small BERTs have read a few questions of the dev part; no rule is read")
        return
    for short, name, what in SETS:
        print("      %-22s %s" % (name + ":", what))
    print()
    t = em["test"]
    mid = {who: float(np.mean([t[s][who][0] for s, _, _ in SETS])) for who, _, _ in WHO}
    f1 = {who: float(np.mean([t[s][who][1] for s, _, _ in SETS])) for who, _, _ in WHO}
    kept = {who: mid[who] / home[who][1] for who, _, _ in WHO}
    print("  the middle of the five sets, the exact match (F1), and its part of the number at home:")
    for who, name, _ in WHO:
        print("    %-9s %5.1f %% (%5.1f %%) is %.2f of %.1f %%" % (who + ":", mid[who], f1[who], kept[who],
                                                                  home[who][1]))
    for who in ("device", "reference"):
        if abs(home[who][1] - WAS[who][0]) > 0.05 or abs(mid[who] - WAS[who][1]) > 0.05:
            print("  the kept answers of the %s are not those of README (%.1f %% at home, %.1f %% in the middle of "
                  "the five sets): no rule is read" % (who, WAS[who][0], WAS[who][1]))
            sys.exit(1)
    print()

    def word(v):
        return ("gives the breadth" if v >= KEEPS else ("does not give the breadth" if v <= NOT else
                                                         "gives a part of the breadth"))

    print("  W: what a reader of the weight of the device has read before its school %s (BERT-tiny keeps %.2f of its "
          "number at home on the questions of other people; the device keeps %.2f, the reference %.2f; %.2f and more "
          "gives, %.2f and less does not)" % (word(kept["tiny"]), kept["tiny"], kept["device"], kept["reference"],
                                              KEEPS, NOT))
    print("  M: at 6.5 times the weight of the device it %s (BERT-mini keeps %.2f; the same thresholds)" % (
        word(kept["mini"]), kept["mini"]))
    gap = mid["tiny"] - mid["device"]
    print("  A: on the questions of other people BERT-tiny answers %s the device (%+.1f points of the exact match in "
          "the middle of the five sets: %.1f %% against %.1f %%; the threshold is %.1f; at home %+.1f)" % (
              "more often than" if gap >= SAME else ("less often than" if gap <= -SAME else "as often as"), gap,
              mid["tiny"], mid["device"], SAME, home["tiny"][1] - home["device"][1]))
    print("  for reading: a set by a set, BERT-tiny against the device: %s; BERT-mini against the device: %s; "
          "BERT-mini against the reference: %s" % (
              ", ".join("%s %+.1f" % (name, t[s]["tiny"][0] - t[s]["device"][0]) for s, name, _ in SETS),
              ", ".join("%s %+.1f" % (name, t[s]["mini"][0] - t[s]["device"][0]) for s, name, _ in SETS),
              ", ".join("%s %+.1f" % (name, t[s]["mini"][0] - t[s]["reference"][0]) for s, name, _ in SETS)))
    print("  for reading: the part of home a set keeps: %s" % "; ".join(
        "%s: the device %.2f, BERT-tiny %.2f, BERT-mini %.2f, the reference %.2f" % (
            (name,) + tuple(t[s][who][0] / home[who][1] for who, _, _ in WHO)) for s, name, _ in SETS))
    print("  for reading: the text that is not Wikipedia (BioASQ) against the four sets of Wikipedia in the middle: "
          "%s" % "; ".join("%s %.1f %% against %.1f %%" % (who, t["bio"][who][0], float(
              np.mean([t[s][who][0] for s in WIKI]))) for who, _, _ in WHO))


if __name__ == "__main__":
    main()
