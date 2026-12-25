"""Stage 165: the answers by the rules of README.  The reference (GPT-2 small, 124 million weights) taught in a school
where the place of a question says nothing (shuf8 of stage 164; tune165.py) beside the reference taught in the school
as it is (stage 162) and beside the device (the cell with the library of 900 MB, whole-6 and a second reader: five,
and asis and shuf of stage 164 when they are there).  They read the same answers:

    alone    every question alone on its page (alone8 of stage 162) -- the rules
    school   the layout of the school: up to five questions on a page, in the order people wrote them
    find     the page a search found (find8 of stage 156)
    edit     the page that was edited (edit8 of stage 159)

"Written": the device gives every byte of the answer more than a half; the reference gives every token of it more
than a half.

    python decide165.py [--some]      # --some: what is not read is left out, the rules are not applied
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage162"))
import decide162 as M  # noqa: E402  (it puts the stages it needs on the path)

R = os.path.join(HERE, "..")
LN2 = M.LN2


def said(rows, keys):
    """The words of a line and the share written: rows[key] is (written, the logarithm[, greedy])."""
    if not keys:
        return "no answers", float("nan")
    w = 100.0 * float(np.mean([rows[k][0] for k in keys]))
    text = "%5.1f %% (%5.2f bits" % (w, -float(np.mean([rows[k][1] for k in keys])) / LN2)
    if len(rows[keys[0]]) > 2:
        text += "; greedy %5.1f %%" % (100.0 * float(np.mean([rows[k][2] for k in keys])))
    return text + ")", w


def places(rows, probes, cond):
    """The shares written by the place of the question on its page of the school."""
    out = []
    for nth in range(5):
        keys = [(p["uuid"], cond) for p in probes if p["nth"] == nth]
        out.append("%4.1f" % (100.0 * float(np.mean([rows[k][0] for k in keys]))) if keys else "  - ")
    return " ".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "data"), help="the answers of the reference of this stage")
    ap.add_argument("--before", default=os.path.join(R, "stage162", "data"), help="alone8, the reference of stage 162")
    ap.add_argument("--readers", default=os.path.join(R, "stage164", "data"), help="asis and shuf of stage 164")
    ap.add_argument("--find", default=os.path.join(R, "stage156", "data"), help="the folder of find8")
    ap.add_argument("--edit", default=os.path.join(R, "stage159", "data"), help="the folder of edit8")
    ap.add_argument("--some", action="store_true", help="a trial: what is there is counted, no rules")
    args = ap.parse_args()
    load = lambda path: [json.loads(l) for l in open(path)]
    new = lambda name: os.path.join(args.data, "gpt165.%s.jsonl" % name)
    old = lambda name: os.path.join(args.before, "gpt162.%s.jsonl" % name)
    AS_IS, SHUF = "the reference, the school as it is (stage 162)", "the reference, the school without the hint"
    out, whole = {}, True

    def section(title, probes, readers, parts, cond_of, by_place=True):
        """readers: (name, rows or None, the cond its keys carry).  Fills out[(title key, name, part)]."""
        nonlocal whole
        print(title)
        for part in parts:
            rows_of = [p for p in probes if part is None or p["part"] == part]
            print("    %s, %d answers" % ("the %s half" % part if part else "all", len(rows_of)))
            for name, rows, cond in readers:
                if rows is None:
                    whole = False
                    print("        %-48s has not read" % name)
                    continue
                keys = [(p["uuid"], cond) for p in rows_of]
                if args.some:
                    keys = [k for k in keys if k in rows]
                text, w = said(rows, keys)
                out[(cond_of, name, part)] = w
                tail = ""
                if by_place and keys and len(keys) == len(rows_of):
                    tail = "   by the place in the school: " + places(rows, rows_of, cond)
                print("        %-48s %s%s%s" % (name, text, tail, " [%d read]" % len(keys) if args.some else ""))

    gpt = lambda path: M.gpt_of(path) if os.path.exists(path) else None

    # the question alone
    alone = load(os.path.join(args.before, "alone-probes.jsonl"))
    device = [("the device: five", M.device_of(os.path.join(args.before, "ll", "five.alone.npy"), alone), "alone")]
    for name in ("asis", "shuf"):
        ll = os.path.join(args.readers, "ll", "%s.alone.npy" % name)
        if os.path.exists(ll):
            device.append(("the device: %s of stage 164" % name, M.device_of(ll, alone), "alone"))
    section("The question alone on its page", alone,
            device + [(AS_IS, gpt(old("alone")), "alone"), (SHUF, gpt(new("alone")), "alone")], ("dev", "test"), "alone")

    # the layout of the school
    find = load(os.path.join(args.find, "find-probes.jsonl"))
    found = M.device_of(os.path.join(args.find, "ll", "five.find.npy"), find)
    given = [p for p in find if p["cond"] == "given"]
    as_school = lambda rows: None if rows is None else {(u, "given"): v for (u, _), v in rows.items()}
    section("The layout of the school (up to five questions on a page, in the order people wrote them; the page given)",
            given, [("the device: five", found, "given"), (AS_IS, as_school(gpt(old("school"))), "given"),
                    (SHUF, as_school(gpt(new("school"))), "given")], ("dev", "test"), "school")

    # the page a search found
    for cond, title in (("all", "among all the paragraphs of SQuAD"), ("valid", "among the articles of the questions")):
        section("The page a search found %s (up to five questions on a page)" % title,
                [p for p in find if p["cond"] == cond],
                [("the device: five", found, cond), (AS_IS, gpt(old("find")), cond), (SHUF, gpt(new("find")), cond)],
                ("dev", "test"), cond, by_place=False)

    # the page that was edited
    edit = load(os.path.join(args.edit, "edit-probes.jsonl"))
    edited = M.device_of(os.path.join(args.edit, "ll", "five.edit.npy"), edit)
    for cond in ("plain", "swap", "made"):
        section("The page that was edited, %s (the test half, every question alone on its page)" % cond,
                [p for p in edit if p["cond"] == cond],
                [("the device: five", edited, cond), (AS_IS, gpt(old("edit")), cond), (SHUF, gpt(new("edit")), cond)],
                (None,), cond, by_place=False)

    if args.some or not whole:
        print("Not everything is read (or a trial): the rules of README are not applied")
        return
    print("The rules of README (the test half)")
    a, b = out[("alone", AS_IS, "test")], out[("alone", SHUF, "test")]
    d = b - a
    print("  R: alone on its page the reference of the school without the hint writes %.1f %% of the answers, the "
          "reference of the school as it is %.1f %% (%+.1f): %s" % (b, a, d, (
              "a school without the hint of the place lifts the reference alone" if d >= 3.0 else
              "a school without the hint of the place does not lift the reference alone" if d < 1.0 else
              "a school without the hint of the place lifts the reference alone a little")))
    print("     the dev half: %.1f %% and %.1f %% (%+.1f)" % (
        out[("alone", SHUF, "dev")], out[("alone", AS_IS, "dev")],
        out[("alone", SHUF, "dev")] - out[("alone", AS_IS, "dev")]))
    best = max((name for name, _, _ in device), key=lambda name: out[("alone", name, "dev")])
    mine = out[("alone", best, "test")]
    d = b - mine
    print("  H: the reader of the device that writes the most on the dev half is %s (%.1f %% there); on the test half "
          "it writes %.1f %% and the reference of the school without the hint %.1f %% (%+.1f for the reference): %s" % (
              best[len("the device: "):], out[("alone", best, "dev")], mine, b, d, (
                  "alone, the device reads level with the reference taught without the hint" if d < 3.0 else
                  "alone, the reference taught without the hint reads better" if d >= 6.0 else
                  "alone, the reference taught without the hint reads a little better")))
    d = out[("all", SHUF, "test")] - out[("all", "the device: five", "test")]
    print("  F: with the page found among all the paragraphs of SQuAD the device writes %.1f %% and the reference of "
          "the school without the hint %.1f %% (%+.1f; the reference of stage 162 %.1f %%): %s" % (
              out[("all", "the device: five", "test")], out[("all", SHUF, "test")], d, out[("all", AS_IS, "test")], (
                  "on a found page the device reads level with it" if d < 3.0 else
                  "on a found page it reads better" if d >= 6.0 else "on a found page it reads a little better")))
    ratio = lambda name, cond: out[(cond, name, None)] / out[("plain", name, None)] if out[("plain", name, None)] else float("nan")
    r = ratio(SHUF, "swap")
    print("  E: the reference of the school without the hint writes %.1f %% of the answers swapped in and %.1f %% of the "
          "answers of the page as it is (%.2f of it; the reference of stage 162 %.2f, the device %.2f); made strings "
          "%.2f (%.2f, %.2f): %s" % (
              out[("swap", SHUF, None)], out[("plain", SHUF, None)], r, ratio(AS_IS, "swap"),
              ratio("the device: five", "swap"), ratio(SHUF, "made"), ratio(AS_IS, "made"),
              ratio("the device: five", "made"), (
                  "it follows the page too" if r >= 0.85 else "it does not follow the page" if r < 0.6 else
                  "it follows the page by a half")))


if __name__ == "__main__":
    main()
