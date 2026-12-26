"""Stage 168: the answer by the rules of README.  The whole device taught on five school texts where the place of a
question says nothing (the first reading first5, the second reader shuf5; the library of 900 MB) beside the ready
device (whole-6 and five: five texts as they are, taught with the library of 8.12 GB), the device of stage 166 taught
on one such text (first-shuf, shuf2) and the reference (GPT-2 small after one school text without the hint, stage
165; after the text as it is, stage 162).  They read the same answers:

    alone    every real question alone on its page (alone8 of stage 162)
    sole     every real question alone on the page a search found for it among all the paragraphs of SQuAD (sole8)
    given    the questions as in the school, the page given (find8 of stage 156)
    all      the page a search found among all the paragraphs of SQuAD, the questions of a page in the order of the
             school (find8)
    valid    the same, the search among the articles of the questions (find8)

"Written": the device gives every byte of the answer more than a half; the reference every token of it.

    python decide168.py --part dev
    python decide168.py                                   # the test half and the rules
    python decide168.py --ll shuf5=PREFIX first5=PREFIX   # a check: PREFIX.alone.npy, PREFIX.find.npy and
                                                          # PREFIX.sole.npy stand in (five and whole-6: sole only;
                                                          # sole-probes=FILE, gpt165-sole=FILE)
"""
import argparse
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(R, "stage162"))
import decide162 as M  # noqa: E402

LN2 = math.log(2.0)
FIRST5, SHUF5, FIVE, W6 = "first5 alone", "shuf5 on first5", "five on whole-6", "whole-6 alone"
SHUF2, FIRST1 = "shuf2 on first-shuf (one text)", "first-shuf alone (one text)"
REF, OLD = "the reference, no hint", "the reference, as it is"


def sign(a, b):
    """Two-sided sign test: the chance of a split at least this uneven among a + b answers only one has written."""
    n, k = a + b, min(a, b)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n)


def share(rows, keys):
    return 100.0 * sum(bool(rows[k][0]) for k in keys) / max(1, len(keys))


def bits(rows, keys):
    return -sum(rows[k][1] for k in keys) / max(1, len(keys)) / LN2


def pair(one, two, keys, names):
    """The same answers read by two: the difference of written (the second minus the first) by the counts."""
    only_1 = sum(bool(one[k][0]) and not two[k][0] for k in keys)
    only_2 = sum(bool(two[k][0]) and not one[k][0] for k in keys)
    both = sum(bool(one[k][0]) and bool(two[k][0]) for k in keys)
    diff = 100.0 * (only_2 - only_1) / max(1, len(keys))
    return diff, "of %d answers both wrote %d, only %s %d, only %s %d (%s - %s %+.1f points; a split this uneven " \
                 "by chance: %.4f)" % (len(keys), both, names[0], only_1, names[1], only_2, names[1], names[0], diff,
                                       sign(only_1, only_2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="test", choices=("test", "dev"))
    ap.add_argument("--data", default=os.path.join(HERE, "data"))
    ap.add_argument("--ll", nargs="*", default=[], help="a check: NAME=PREFIX, the readings PREFIX.TEXT.npy stand in "
                                                        "for a reader; sole-probes=FILE; gpt165-sole=FILE")
    args = ap.parse_args()
    stand = dict(item.split("=", 1) for item in args.ll)
    if stand:
        print("A CHECK, NOT THE RUN: %s" % ", ".join("%s is read from %s" % kv for kv in sorted(stand.items())))

    def mine(name, text):
        if name in stand:
            return "%s.%s.npy" % (stand[name], text)
        return os.path.join(args.data, "ll", "%s.%s.npy" % (name, text))

    load = lambda path: [json.loads(l) for l in open(path)]
    every_alone = load(os.path.join(R, "stage162", "data", "alone-probes.jsonl"))
    every_find = load(os.path.join(R, "stage156", "data", "find-probes.jsonl"))
    alone = [p for p in every_alone if p["part"] == args.part]
    find = [p for p in every_find if p["part"] == args.part]
    ll = lambda stage, name: os.path.join(R, stage, "data", "ll", name)
    gpt = lambda stage, name: M.gpt_of(os.path.join(R, "stage%d" % stage, "data", "gpt%d.%s.jsonl" % (stage, name)))
    as_given = lambda rows: {(u, "given"): v for (u, _), v in rows.items()}
    lone = [(W6, M.device_of(ll("stage164", "whole-6.alone.npy"), every_alone)),
            (FIRST1, M.device_of(ll("stage166", "first-shuf.alone.npy"), every_alone)),
            (FIRST5, M.device_of(mine("first5", "alone"), every_alone)),
            (FIVE, M.device_of(ll("stage162", "five.alone.npy"), every_alone)),
            (SHUF2, M.device_of(ll("stage166", "shuf2.alone.npy"), every_alone)),
            (SHUF5, M.device_of(mine("shuf5", "alone"), every_alone)),
            (REF, gpt(165, "alone")), (OLD, gpt(162, "alone"))]
    found = [(W6, M.device_of(ll("stage156", "whole-6.find.npy"), every_find)),
             (FIRST5, M.device_of(mine("first5", "find"), every_find)),
             (FIVE, M.device_of(ll("stage156", "five.find.npy"), every_find)),
             (SHUF2, M.device_of(ll("stage166", "shuf2.find.npy"), every_find)),
             (SHUF5, M.device_of(mine("shuf5", "find"), every_find))]
    ref_find, old_find = gpt(165, "find"), gpt(162, "find")
    # (the way, its title, the answers, the readers, by the place in the school, by "the answer is on the page")
    layouts = [("alone", "Every question alone on its page (alone8)", alone, lone, True, False)]
    sole_probes = stand.get("sole-probes", os.path.join(args.data, "sole", "sole-probes.jsonl"))
    sole_files = [mine(name, "sole") for name in ("whole-6", "first5", "five", "shuf5")]
    whole = os.path.exists(sole_probes) and all(os.path.exists(f) for f in sole_files)
    if whole:
        every_sole = load(sole_probes)
        readers = [(name, M.device_of(f, every_sole)) for name, f in zip((W6, FIRST5, FIVE, SHUF5), sole_files)]
        ref_sole = stand.get("gpt165-sole", os.path.join(args.data, "gpt165.sole.jsonl"))
        if os.path.exists(ref_sole):
            readers.append((REF, M.gpt_of(ref_sole)))
        layouts.append(("sole", "Every question alone on the page a search found for it among all the paragraphs "
                                "of SQuAD (sole8)", [p for p in every_sole if p["part"] == args.part], readers, True,
                        True))
    layouts += [
        ("given", "The questions as in the school, the page given (find8)", [p for p in find if p["cond"] == "given"],
         found + [(REF, as_given(gpt(165, "school"))), (OLD, as_given(gpt(162, "school")))], True, False),
        ("all", "The page a search found among all the paragraphs of SQuAD, the questions of a page in the order of "
                "the school (find8)", [p for p in find if p["cond"] == "all"],
         found + [(REF, ref_find), (OLD, old_find)], False, True),
        ("valid", "The page a search found among the articles of the questions, the questions of a page in the "
                  "order of the school (find8)", [p for p in find if p["cond"] == "valid"],
         found + [(REF, ref_find), (OLD, old_find)], False, True)]
    got, keys_of = {}, {}
    for cond, title, probes, readers, by_place, by_inside in layouts:
        keys = keys_of[cond] = [(p["uuid"], p["cond"]) for p in probes]
        start = [k for k, p in zip(keys, probes) if p["nth"] == 0]
        later = [k for k, p in zip(keys, probes) if p["nth"] > 0]
        print("%s, the library of 900 MB: %d answers of the %s half" % (title, len(keys), args.part))
        for name, rows in readers:
            got[(name, cond)] = rows
            line = "    %-32s written %5.1f %%; the answer costs %5.2f bits" % (name, share(rows, keys), bits(rows, keys))
            if by_place:
                line += "; by the place on the page of the school: %s; the first question (%d) %.1f %%, the later " \
                        "ones (%d) %.1f %%" % (" ".join("%4.1f" % share(rows, [k for k, p in zip(keys, probes)
                                                                             if p["nth"] == nth]) for nth in range(5)),
                                               len(start), share(rows, start), len(later), share(rows, later))
            if by_inside:
                inside = [k for k, p in zip(keys, probes) if p.get("inside", True)]
                line += "; where the answer stands on the page that was found (%d) %.1f %%" % (
                    len(inside), share(rows, inside))
            print(line)
    said = {}
    print("The same answers by two (the %s half)" % args.part)
    for cond, title, probes, readers, by_place, by_inside in layouts:
        keys = keys_of[cond]
        have = lambda name: (name, cond) in got
        d, words = pair(got[(FIVE, cond)], got[(SHUF5, cond)], keys, ("five", "shuf5"))
        said[cond] = d
        print("  %s, five and shuf5: %s" % (cond, words))
        if by_place:
            for what, some in (("the first question of a page", [k for k, p in zip(keys, probes) if p["nth"] == 0]),
                               ("the later questions", [k for k, p in zip(keys, probes) if p["nth"] > 0])):
                print("  %s, five and shuf5, %s: %s" % (cond, what, pair(
                    got[(FIVE, cond)], got[(SHUF5, cond)], some, ("five", "shuf5"))[1]))
        if have(SHUF2):
            print("  %s, shuf2 (one text) and shuf5: %s" % (cond, pair(
                got[(SHUF2, cond)], got[(SHUF5, cond)], keys, ("shuf2", "shuf5"))[1]))
        if have(REF):
            e, words = pair(got[(SHUF5, cond)], got[(REF, cond)], keys, ("shuf5", "the reference"))
            said[("ref", cond)] = e
            print("  %s, shuf5 and the reference without the hint: %s" % (cond, words))
            d5, words = pair(got[(FIVE, cond)], got[(REF, cond)], keys, ("five", "the reference"))
            said[("ref5", cond)] = d5
            print("  %s, five and the reference without the hint: %s" % (cond, words))
        else:
            print("  %s: the reference without the hint has not read" % cond)
        print("  %s, the first readings alone, whole-6 and first5: %s" % (cond, pair(
            got[(W6, cond)], got[(FIRST5, cond)], keys, ("whole-6", "first5"))[1]))
    print("  alone, the first readings alone, first-shuf (one text) and first5: %s" % pair(
        got[(FIRST1, "alone")], got[(FIRST5, "alone")], keys_of["alone"], ("first-shuf", "first5"))[1])

    logs = os.path.join(os.path.dirname(os.path.abspath(args.data)),
                        "logs-small" if os.path.basename(os.path.abspath(args.data)) == "data-small" else "logs")
    print("The schools (the dev half of the questions alone; the round and the epoch are chosen by it)")
    for name in ("first5", "shuf5"):
        path = os.path.join(logs, "teach-%s.log" % name)
        if not os.path.exists(path):
            print("  %s: no log" % name)
            continue
        for line in open(path, errors="replace"):
            if " dev: " in line or "teach done" in line:
                print("  %s: %s" % (name, line.strip()[:150]))
    if args.part != "test":
        return
    print("The rules of README (the test half of the real questions)%s" % (" -- A CHECK, NOT THE RUN" if stand else ""))
    n, s, e = said["alone"], said["given"], said[("ref", "alone")]
    keys = keys_of["alone"]
    print("  N: alone on its page shuf5 writes %.1f %% of the answers, five %.1f %% (%+.1f); the answer costs %.2f "
          "bits against %.2f: %s" % (
              share(got[(SHUF5, "alone")], keys), share(got[(FIVE, "alone")], keys), n,
              bits(got[(SHUF5, "alone")], keys), bits(got[(FIVE, "alone")], keys),
              "a device taught on five texts without the hint of the place reads a question that stands alone "
              "better than the ready one" if n >= 1.5 else
              "a device taught on five texts without the hint of the place does not read a question that stands "
              "alone better than the ready one" if n < 0.5 else
              "a device taught on five texts without the hint of the place reads a question that stands alone a "
              "little better than the ready one"))
    if whole:
        f, keys = said["sole"], keys_of["sole"]
        print("  F: alone on the page a search found shuf5 writes %.1f %%, five %.1f %% (%+.1f); the answer costs "
              "%.2f bits against %.2f: %s" % (
                  share(got[(SHUF5, "sole")], keys), share(got[(FIVE, "sole")], keys), f,
                  bits(got[(SHUF5, "sole")], keys), bits(got[(FIVE, "sole")], keys),
                  "on the page that was found it reads better than the ready one" if f >= 1.5 else
                  "on the page that was found it does not read better than the ready one" if f < 0.5 else
                  "on the page that was found it reads a little better than the ready one"))
        if ("ref5", "sole") in said:
            d = said[("ref5", "sole")]
            print("  D: alone on the page a search found the reference without the hint writes %.1f %%, five %.1f %% "
                  "(%+.1f); shuf5 %.1f %% (the reference %+.1f): %s" % (
                      share(got[(REF, "sole")], keys), share(got[(FIVE, "sole")], keys), d,
                      share(got[(SHUF5, "sole")], keys), said[("ref", "sole")],
                      "on the page that was found the ready device reads as the reference" if d < 3.0 else
                      "on the page that was found the reference reads better than the ready device" if d >= 6.0 else
                      "on the page that was found the reference reads a little better than the ready device"))
        else:
            print("  D: the reference has not read sole8, the rule is not applied")
    else:
        print("  F, D: sole8 is not read by all the four, the rules are not applied")
    keys = keys_of["given"]
    print("  S: in the layout of the school shuf5 writes %.1f %%, five %.1f %% (%+.1f): %s" % (
        share(got[(SHUF5, "given")], keys), share(got[(FIVE, "given")], keys), s,
        "in the layout of the school it loses nothing" if s >= -1.5 else
        "in the layout of the school it loses" if s <= -3.0 else
        "in the layout of the school it loses a little"))
    keys = keys_of["alone"]
    print("  E: alone on its page the reference without the hint writes %.1f %%, shuf5 %.1f %% (%+.1f): %s" % (
        share(got[(REF, "alone")], keys), share(got[(SHUF5, "alone")], keys), e,
        "the device reads as the reference" if e < 3.0 else
        "the reference reads better" if e >= 6.0 else
        "the reference reads a little better"))


if __name__ == "__main__":
    main()
