"""Stage 221: the decision.  The dictionary of the light device is counted on the spot (kind201.py: the pairs of
neighbour words of the first 90 MB of the library, a decomposition, nothing taught).  Counted on another number of
threads it is not the same file number for number.  Here every dictionary is compared with the file of stage 201 and
the answers of the reader w090 over it with the answers of stage 212 over the file: the dev parts of SQuAD alone and
of the five other sets of stage 188.

    python decide221.py --data data --file counted-00090.npz --was ANSWERS --threads 4 1 2 --size 90
                        --probes alone-probes.jsonl other-probes-1.jsonl other-probes-2.jsonl
                        --gold gold175.json gold188.json [--trial]

--trial: there is no file and no answers of stage 212 to compare with -- the dictionary of the first number of
threads and its answers stand for them; no rule is read.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.environ.get("MX_RESULTS") or os.path.join(HERE, ".."), "stage175"))
from span175 import scores_of  # noqa: E402

SAME, CLOSE = 98.0, 0.5    # the same answer at so many % of the questions and the home within so many points: no matter
FEW, FAR = 95.0, 1.0       # fewer the same answers or the home farther: the number of threads matters
TEXTS = ("alone", "o1", "o2")
SETS = (("alone", "SQuAD (home)"), ("re", "RelationExtraction"), ("nq", "NaturalQuestionsShort"), ("drop", "DROP"),
        ("hotpot", "HotpotQA"), ("bio", "BioASQ"))


def pct(v):
    return 100.0 * float(np.mean(v)) if len(v) else float("nan")


def rows(path):
    with open(path) as fh:
        return [json.loads(line) for line in fh]


def compare(a, b):
    """What differs between two dictionaries: a line of text, and whether they are the same number for number."""
    if sorted(a.files) != sorted(b.files) or any(a[k].shape != b[k].shape for k in a.files):
        return "the files are not of one shape", False
    if not np.array_equal(a["ids"], b["ids"]):
        return "the words are not the same %d words" % len(a["ids"]), False
    x, y = a["vec"].astype(np.float64), b["vec"].astype(np.float64)
    off = x != y
    norm = np.sqrt((x * x).sum(1) * (y * y).sum(1))
    cos = np.where(norm > 0, (x * y).sum(1) / np.maximum(norm, 1e-30), 1.0)  # a word with no numbers: 1
    same = bool(not off.any() and all(np.array_equal(a[k], b[k]) for k in a.files))
    if same:
        return "the same %d words, the same file number for number" % len(a["ids"]), True
    scale = float(np.abs(y).mean())
    return ("the same %d words; %d of the %d numbers differ (%.3f %%), in %d of the words; the largest difference "
            "%.5f, the mean size of a number %.5f; the cosine of the two vectors of a word: the least %.6f, the "
            "middle word %.6f" % (len(a["ids"]), int(off.sum()), off.size, 100.0 * off.mean(), int(off.any(1).sum()),
                                 float(np.abs(x - y).max()), scale, float(cos.min()), float(np.median(cos)))), False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="vectors-T/counted-SIZE.npz and answers/tT.TEXT.jsonl")
    ap.add_argument("--file", required=True, help="the dictionary of stage 201")
    ap.add_argument("--was", required=True, help="the folder with w090.alone.jsonl, w090.o1.jsonl, w090.o2.jsonl")
    ap.add_argument("--threads", type=int, nargs="+", required=True, help="the first is the number of the file")
    ap.add_argument("--size", type=int, required=True)
    ap.add_argument("--probes", nargs=3, required=True)
    ap.add_argument("--gold", nargs=2, required=True)
    ap.add_argument("--trial", action="store_true")
    args = ap.parse_args()
    gold = {}
    for path in args.gold:
        with open(path) as fh:
            gold.update(json.load(fh))
    probes = {}
    for path in args.probes:
        for p in rows(path):
            if p["part"] == "dev":
                probes[p["uuid"]] = p
    said = {}
    for t in args.threads:
        said[t] = {}
        for text in TEXTS:
            for a in rows(os.path.join(args.data, "answers", "t%d.%s.jsonl" % (t, text))):
                assert a["part"] == "dev" and a["uuid"] in probes and a["uuid"] not in said[t]
                said[t][a["uuid"]] = a["answer"]
    first = args.threads[0]
    if args.trial:
        was, what = said[first], "the answers over the dictionary of %d threads" % first
    else:
        was = {}
        for text in TEXTS:
            for a in rows(os.path.join(args.was, "w090.%s.jsonl" % text)):
                if a["part"] == "dev":
                    was[a["uuid"]] = a["answer"]
        what = "the answers of stage 212 over the file"
    keys = sorted(was)
    for t in args.threads:
        assert sorted(said[t]) == keys, "threads %d: %d answers, not the %d of %s" % (t, len(said[t]), len(keys), what)
    vec = {t: np.load(os.path.join(args.data, "vectors-%d" % t, "counted-%05d.npz" % args.size)) for t in args.threads}
    ref = vec[first] if args.trial else np.load(args.file)

    print("Stage 221: the dictionary counted on the spot and the number of threads (the first %d MB of the library; "
          "the reader w090 of stage 212, nothing is taught)" % args.size)
    print()
    print("  the dictionary against %s:" % ("the dictionary of %d threads" % first if args.trial
                                           else "the file of stage 201 (counted on four threads)"))
    exact = {}
    for t in args.threads:
        with open(os.path.join(args.data, "vectors-%d" % t, "seconds")) as fh:
            seconds = int(fh.read())
        line, exact[t] = compare(vec[t], ref)
        print("    %d thread%s, counted in %d seconds: %s" % (t, "" if t == 1 else "s", seconds, line))
    em = lambda d, us: pct([scores_of(d[u], gold[u])[0] for u in us])  # noqa: E731
    by = {short: [u for u in keys if probes[u]["cond"] == short] for short, _ in SETS}
    assert sum(len(v) for v in by.values()) == len(keys)
    home, others = by["alone"], [short for short, _ in SETS[1:] if by[short]]
    print()
    print("  the dev parts, the exact match of the reader w090: %s; then over the dictionary of every number of "
          "threads" % what)
    print("    %-24s %5s %8s" % ("", "", "was") + "".join("%8s" % ("%d thr" % t) for t in args.threads))
    for short, name in SETS:
        if by[short]:
            print("    %-24s %5d %8.1f" % (name + ":", len(by[short]), em(was, by[short])) + "".join(
                "%8.1f" % em(said[t], by[short]) for t in args.threads))
    mid = lambda d: float(np.mean([em(d, by[s]) for s in others])) if others else float("nan")  # noqa: E731
    print("    %-24s %5s %8.1f" % ("the other sets, middle:", "", mid(was)) + "".join(
        "%8.1f" % mid(said[t]) for t in args.threads))
    print()
    verdicts = {}
    for t in args.threads:
        same = pct([said[t][u] == was[u] for u in keys])
        a = np.array([scores_of(said[t][u], gold[u])[0] for u in keys])
        b = np.array([scores_of(was[u], gold[u])[0] for u in keys])
        gap = em(said[t], home) - em(was, home)
        verdicts[t] = (same, gap)
        print("  %d thread%s: the same answer as before at %d of the %d questions (%.2f %%); right where it was not "
              "%d, not right where it was %d; at home %+.2f, the other sets in the middle %+.2f" % (
                  t, "" if t == 1 else "s", int(round(same * len(keys) / 100.0)), len(keys), same,
                  int((a * (1 - b)).sum()), int(((1 - a) * b).sum()), gap, mid(said[t]) - mid(was)))
    print()
    if args.trial:
        print("  a trial: no rule is read")
        return
    t4 = args.threads[0]
    print("  the chain: the dictionary counted today on %d threads is %s; the reader over it gives the answer of "
          "stage 212 at %.2f %% of the questions" % (
              t4, "the file of stage 201 number for number" if exact[t4] else "NOT the file of stage 201",
              verdicts[t4][0]))
    rest = args.threads[1:]
    if all(verdicts[t][0] >= SAME and abs(verdicts[t][1]) <= CLOSE for t in rest):
        p = "the number of threads does not matter to the answers"
    elif any(verdicts[t][0] < FEW or abs(verdicts[t][1]) > FAR for t in rest):
        p = "the number of threads matters to the answers"
    else:
        p = "the number of threads matters a little (at the threshold)"
    print("  P: %s (%s; no matter: the same answer at %.0f %% of the questions and more and the home within %.1f "
          "point; matters: fewer than %.0f %% or the home farther than %.1f)" % (
              p, "; ".join("%d thread%s: the same answer at %.2f %%, at home %+.2f" % (
                  t, "" if t == 1 else "s", verdicts[t][0], verdicts[t][1]) for t in rest), SAME, CLOSE, FEW, FAR))
    print("  D: %s" % ("the light device becomes the device of the notebook by default (the generator is changed and "
                       "the notebook is checked again by a step of its own)" if p.endswith("does not matter to the answers")
                       else "the dictionary of 900 MB stays the default of the notebook"))


if __name__ == "__main__":
    main()
