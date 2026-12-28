"""Stage 191: the decision.  run191.sh leaves in the folder of logs what same191.py found for every pair of tables
(by the pass over the library and from its index), the seconds of both and of the sorting.  The rules E and S are
those of README.

    python decide191.py --logs logs
"""
import argparse
import json
import os

TEN, THREE = 10.0, 3.0  # S: how many times the pass is longer than the answer of the index
CASES = (("head90", "the head of alone8, the library of 90 MB"),
         ("pages90", "the made-up pages, the library of 90 MB"),
         ("head900", "the head of alone8, the library of 900 MB"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", required=True)
    args = ap.parse_args()
    get = lambda name: json.load(open(os.path.join(args.logs, name)))
    index = get("index.json")
    print("STAGE 191: the library as an index")
    print("  the index of %s of the library: %d MB on the disk, sorted in %d s" % (
        "all 900 MB" if index["whole"] else "the first 90 MB", index["mb"], index["build"]))
    cases = {}
    for name, what in CASES:
        if not os.path.exists(os.path.join(args.logs, "same-%s.json" % name)):
            continue
        same, sec = get("same-%s.json" % name), get("seconds-%s.json" % name)
        cases[name] = (same, sec)
        print("  %s: %d of %d files of the tables are the same (%d pairs of a context and a byte); the pass %d s, "
              "the index %d s (%.1f times)" % (
                  what, same["same"], same["files"], same["pairs"], sec["pass"], sec["index"],
                  sec["pass"] / max(sec["index"], 1)))
    assert "head90" in cases and "pages90" in cases
    exact = all(same["same"] == same["files"] for same, _ in cases.values())
    print("  E: %s (%d of %d files of %d pairs of tables are the same)" % (
        "the index answers as the pass" if exact else "the index does not answer as the pass",
        sum(s["same"] for s, _ in cases.values()), sum(s["files"] for s, _ in cases.values()), len(cases)))
    name = "head900" if "head900" in cases else "head90"
    sec = cases[name][1]
    times = sec["pass"] / max(sec["index"], 1)
    if times >= TEN:
        verdict = "the library need not be read again: ten times cheaper and more"
    elif times < THREE:
        verdict = "the index is hardly cheaper than the pass"
    else:
        verdict = "the index is several times cheaper than the pass"
    print("  S: %s (%s: the pass takes %.1f times the answer of the index, %d s against %d s; %.0f and more: ten "
          "times, under %.0f: hardly)" % (verdict, dict(CASES)[name], times, sec["pass"], sec["index"], TEN, THREE))


if __name__ == "__main__":
    main()
