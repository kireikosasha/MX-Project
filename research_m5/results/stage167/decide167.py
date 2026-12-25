"""Stage 167: the law of a school without a teacher -- the rules P, Q and G of README and what stands beside them.

Every reader reads the questions that stand alone on their pages (alone8 of stage 162, the library of 900 MB); the
rules are counted on the test half (1521 answers), "written" is every byte of the answer above a half.

    python decide167.py [--data data] [--ll NAME=PREFIX ...]

--ll is for a check before the run: the reading of NAME is taken from PREFIX.alone.npy and PREFIX.find.npy.
"""
import argparse
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(R, "stage162"))
import decide162 as M  # noqa: E402

LN2 = math.log(2.0)
SAID = {"first": "the first reading alone (whole-6)",
        "few64": "few64: a sixty-fourth of the school text, from nothing",
        "then64": "then64: crossw, then the sixty-fourth",
        "few16": "few16: a sixteenth, from nothing",
        "thenq16": "thenq16: a quarter of cross8, then the sixteenth",
        "thenh16": "thenh16: a half of cross8, then the sixteenth",
        "then16": "then16: the whole cross8, then the sixteenth",
        "few4": "few4: a quarter, from nothing",
        "then4": "then4: crossw, then the quarter",
        "full": "full: the whole school text, from nothing",
        "then1": "then1: crossw, then the whole school text",
        "asis": "asis of stage 164 (the recipe of full)",
        "few163": "few of stage 163 (a sixteenth, the other way)",
        "then163": "then of stage 163 (the other way)",
        "three": "three",
        "five": "five (the ready device)"}
LONE = ("first", "few64", "then64", "few16", "thenq16", "thenh16", "then16", "few4", "then4", "full", "then1", "asis",
        "few163", "then163", "five")
GIVEN = ("first", "full", "then1", "asis", "three", "five")
AFTER = ("few64", "then64", "thenh16")


def sign(a, b):
    """Two-sided sign test: the chance of a split at least this uneven among a + b answers only one has written."""
    n, k = a + b, min(a, b)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n)


def pair(rows, one, two, keys):
    a, b = rows[one], rows[two]
    only_1 = sum(a[k][0] and not b[k][0] for k in keys)
    only_2 = sum(b[k][0] and not a[k][0] for k in keys)
    both = sum(a[k][0] and b[k][0] for k in keys)
    bits = lambda r: -sum(r[k][1] for k in keys) / len(keys) / LN2
    return "of %d answers both wrote %d, only %s %d, only %s %d (%s - %s %+.2f points; a split this uneven by " \
           "chance: %.4f); bits %.2f and %.2f" % (
               len(keys), both, one, only_1, two, only_2, two, one, 100.0 * (only_2 - only_1) / len(keys),
               sign(only_1, only_2), bits(a), bits(b))


def table(rows, names, probes):
    share = lambda keys, r: 100.0 * sum(r[k][0] for k in keys) / max(1, len(keys))
    keys = [(p["uuid"], p["cond"]) for p in probes]
    place = [[(p["uuid"], p["cond"]) for p in probes if p["nth"] == nth] for nth in range(5)]
    later = [(p["uuid"], p["cond"]) for p in probes if p["nth"] > 0]
    print("      %-52s written   bits   by the place in the school: 1 / 2 / 3 / 4 / 5      later" % "")
    for name in names:
        if name not in rows:
            continue
        r = rows[name]
        print("      %-52s %5.1f %%  %5.2f   %s   %5.1f" % (
            SAID[name], share(keys, r), -sum(r[k][1] for k in keys) / len(keys) / LN2,
            " / ".join("%4.1f" % share(some, r) for some in place), share(later, r)))


def pairs(rows, probes, wanted):
    keys = [(p["uuid"], p["cond"]) for p in probes]
    later = [(p["uuid"], p["cond"]) for p in probes if p["nth"] > 0]
    for one, two in wanted:
        if one in rows and two in rows:
            print("      %s and %s: %s" % (one, two, pair(rows, one, two, keys)))
            print("      %s and %s, the questions that were not the first of a page: %s" % (
                one, two, pair(rows, one, two, later)))


def school(logs, names):
    """What the logs of the teaching say: the dev half of the questions alone after every epoch."""
    for name in names:
        path = os.path.join(logs, "teach-%s.log" % name)
        if not os.path.exists(path):
            continue
        text = open(path).read()
        got = re.findall(r"epoch \d+  dev: alone: written ([0-9.]+) % of \d+, an answer costs ([0-9.]+) bits", text)
        kept = re.search(r"kept epoch (\d+) of (\d+)", text)
        began = re.search(r"READER163: the reader begins from (\S+) \(its epoch (\d+)\)", text)
        print("      %-8s written %s %%; bits %s; %s%s" % (
            name, " / ".join(g[0] for g in got), " / ".join(g[1] for g in got),
            "kept epoch %s of %s" % kept.groups() if kept else "not finished",
            "; begins from %s (its epoch %s)" % began.groups() if began else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "data"))
    ap.add_argument("--ll", nargs="*", default=[], help="a check: NAME=PREFIX")
    args = ap.parse_args()
    load = lambda path: [json.loads(line) for line in open(path)]
    alone = load(os.path.join(R, "stage162", "data", "alone-probes.jsonl"))
    find = [p for p in load(os.path.join(R, "stage156", "data", "find-probes.jsonl")) if p["cond"] == "given"]
    prefix = {name: os.path.join(args.data, "ll", name) for name in SAID}
    prefix.update(first=None, asis=os.path.join(R, "stage164", "data", "ll", "asis"),
                  few163=os.path.join(R, "stage163", "data", "ll", "few"),
                  then163=os.path.join(R, "stage163", "data", "ll", "then"), three=None, five=None)
    for item in args.ll:
        name, path = item.split("=", 1)
        assert name in SAID, name
        prefix[name] = path
    files = {name: {"alone": p + ".alone.npy", "find": p + ".find.npy"} for name, p in prefix.items() if p}
    files["first"] = {"alone": os.path.join(R, "stage164", "data", "ll", "whole-6.alone.npy"),
                      "find": os.path.join(R, "stage156", "data", "ll", "whole-6.find.npy")}
    files["three"] = {"alone": "", "find": os.path.join(R, "stage158", "data", "ll", "three.find.npy")}
    files["five"] = {"alone": os.path.join(R, "stage162", "data", "ll", "five.alone.npy"),
                     "find": os.path.join(R, "stage156", "data", "ll", "five.find.npy")}
    lone = {n: M.device_of(files[n]["alone"], alone) for n in LONE if os.path.exists(files[n]["alone"])}
    given = {n: M.device_of(files[n]["find"], find) for n in GIVEN if os.path.exists(files[n]["find"])}
    if args.ll:
        print("A CHECK, NOT THE RUN: %s" % ", ".join(args.ll))
    need = ("full", "then1", "few4", "then4", "few16", "then16", "thenq16")
    missing = [n for n in need if n not in lone]
    if missing:
        print("not read yet: %s" % ", ".join(missing))

    rules = ("first", "few16", "thenq16", "then16", "few4", "then4", "full", "then1", "asis", "few163", "then163",
             "five")
    wanted = (("full", "then1"), ("few4", "then4"), ("thenq16", "then16"), ("few16", "then16"), ("asis", "full"),
              ("asis", "then1"), ("first", "few16"), ("then1", "five"))
    for part in ("test", "dev", "both"):
        some = [p for p in alone if part == "both" or p["part"] == part]
        print("Every question alone on its page (alone8), the library of 900 MB: %d answers of %s" % (
            len(some), "both halves" if part == "both" else "the %s half" % part))
        table(lone, rules, some)
        pairs(lone, some, wanted)
    for part in ("test", "dev"):
        some = [p for p in find if p["part"] == part]
        print("The questions as in the school (find8, the page given): %d answers of the %s half" % (len(some), part))
        table(given, GIVEN, some)
        pairs(given, some, (("full", "then1"), ("asis", "then1"), ("asis", "full")))
    logs = os.path.join(os.path.dirname(os.path.abspath(args.data)),
                        "logs-small" if os.path.basename(os.path.abspath(args.data)) == "data-small" else "logs")
    print("The schools by epochs (the dev half of the questions alone)")
    school(logs, ("crossq", "crossh", "crossw", "few64", "then64", "few16", "thenq16", "thenh16", "then16", "few4",
                  "then4", "full", "then1"))

    test = [(p["uuid"], p["cond"]) for p in alone if p["part"] == "test"]
    wrote = lambda name: sum(lone[name][k][0] for k in test)
    if not missing:
        def rule(letter, one, two, yes, no, some):
            a, b = wrote(one), wrote(two)
            diff = 100.0 * (b - a) / len(test)
            word = yes if diff >= 1.5 else no if diff < 0.5 else some
            print("  %s: %s writes %.1f %% of the answers (%d of %d), %s %.1f %% (%d): %+.2f points: %s" % (
                letter, one, 100.0 * a / len(test), a, len(test), two, 100.0 * b / len(test), b, diff, word))

        print("The rules of README (the test half of the questions alone, %d answers)" % len(test))
        rule("P", "full", "then1",
             "a school without a teacher raises a reader that has a whole text of questions of people",
             "a school without a teacher does not raise a reader that has a whole text of questions of people",
             "a school without a teacher raises a reader that has a whole text of questions of people a little")
        rule("Q", "few4", "then4",
             "with a quarter of a text a school without a teacher saves the questions of people",
             "with a quarter of a text a school without a teacher does not save the questions of people",
             "with a quarter of a text a school without a teacher saves the questions of people a little")
        rule("G", "thenq16", "then16",
             "what a school without a teacher gives grows with its size",
             "what a school without a teacher gives does not grow with its size",
             "what a school without a teacher gives grows with its size a little")
        a, b = wrote("few16"), wrote("then16")
        print("  no rule, B of stage 163 again in this way: few16 %.1f %%, then16 %.1f %% (%+.2f points; stage 163 "
              "the other way: %+.2f)" % (100.0 * a / len(test), 100.0 * b / len(test), 100.0 * (b - a) / len(test),
                                         100.0 * (wrote("then163") - wrote("few163")) / len(test)))
        a, b = wrote("asis"), wrote("full")
        print("  no rule, the same recipe taught twice: asis of stage 164 %.1f %% (%d), full %.1f %% (%d)" % (
            100.0 * a / len(test), a, 100.0 * b / len(test), b))

    if not any(n in lone for n in AFTER):
        print("With no rule, after the rules: not read yet")
        return
    print("With no rule, after the rules: a sixty-fourth of the school text and a half of cross8")
    ladder = ("first", "few64", "then64", "few16", "thenq16", "thenh16", "then16")
    for part in ("test", "dev", "both"):
        some = [p for p in alone if part == "both" or p["part"] == part]
        print("    alone8, %s" % ("both halves" if part == "both" else "the %s half" % part))
        table(lone, ladder, some)
        pairs(lone, some, (("few64", "then64"), ("first", "few64"), ("first", "then64"), ("thenq16", "thenh16"),
                           ("thenh16", "then16")))


if __name__ == "__main__":
    main()
