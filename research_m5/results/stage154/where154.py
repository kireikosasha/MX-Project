"""A look at the dev half of the real questions (the test half is not touched): where the choice of the place fails.
For the first reading alone and for both readings, at the place where each answer begins:
  the rank of the best candidate that is the first word of the answer; how far (in words) the candidate with the most
  weight stands from the nearest such candidate; whether such a candidate is inside the run the second reading reads;
  the same by the first word of the question; and, of the answers whose first word is chosen right, how many are
  written and which byte fails first.

    python where154.py --first FIRST.pt --again AGAIN.pt --counts C --states S --probes P --ll LL.npy
"""
import argparse
import collections
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
for stage in ("stage148", "stage146", "stage145", "stage144", "stage141"):
    sys.path.insert(0, os.path.join(HERE, "..", stage))
import point146 as P  # noqa: E402
import point148  # noqa: E402
import states144  # noqa: E402
from point144 import HALF  # noqa: E402

ASK = ("what", "who", "when", "where", "which", "how", "why", "in", "the")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--first", required=True)
    ap.add_argument("--again", required=True)
    ap.add_argument("--counts", required=True)
    ap.add_argument("--states", required=True)
    ap.add_argument("--probes", required=True)
    ap.add_argument("--ll", required=True, help="the reading of both, bytes")
    ap.add_argument("--part", default="dev", choices=("dev",))
    args = ap.parse_args()
    torch.set_num_threads(1)
    first = P.head_of(args.first)[0]
    again, kept = point148.again_of(args.again)
    tau = kept["tau"]
    points = states144.load(args.states)
    words = P.Words(points, P.counts_of(args.counts))
    with open(args.probes) as fh:
        probes = [p for p in map(json.loads, fh) if p["split"] == "valid" and p["part"] == args.part]
    x = np.asarray(points.x)
    probes = [p for p in probes if P.IS_WORD[x[p["at"]]]]
    out = np.load(args.ll)
    where = {int(a): i for i, a in enumerate(points.at)}
    made = P.keys_of(first, points)
    order = sorted(range(len(probes)), key=lambda i: probes[i]["at"])
    rows = []
    for s in range(0, len(order), 64):
        part = order[s:s + 64]
        pts = np.array([where[probes[i]["at"]] for i in part])
        logw, logw2, lead, clen, _ = point148.both_readings(first, again, points, words, pts, made, tau)
        _, _, _, kept_b = point148.batch_of(first, points, words, pts, made, tau, again.width)
        run = {int(p): set(map(int, idx)) for p, idx in zip(kept_b["pts"], kept_b["idx"])}
        there = points.candidates(pts)[3]
        right = there & (lead >= clen) & (clen == points.run[pts][:, None])
        for b, i in enumerate(part):
            p = probes[i]
            r = np.flatnonzero(right[b])
            line0 = int(np.flatnonzero(x[:p["at"]] == 10)[-1]) + 1
            ask = bytes(x[line0:p["at"]]).decode("utf-8", "replace")
            row = dict(p=p, ask=ask, many=int(there[b].sum()), right=len(r), looked=int(pts[b]) in run,
                       inrun=bool(len(r)) and int(pts[b]) in run and bool(run[int(pts[b])] & set(map(int, r))))
            for name, lw in (("one", logw), ("two", logw2)):
                w = np.exp(np.asarray(lw[b], dtype=np.float64))
                top = int(w[1:].argmax())
                row[name] = dict(none=float(w[0]), top=top, hit=bool(right[b, top]),
                                 rank=int((w[1:] > w[1:][r].max()).sum()) if len(r) else -1,
                                 far=int(np.abs(r - top).min()) if len(r) else -1,
                                 mass=float(w[1:][r].sum()) if len(r) else 0.0, topw=float(w[1:][top]))
            got = out[p["at"]:p["at"] + p["length"]]
            row["written"] = bool((got > HALF).all())
            bad = np.flatnonzero(got <= HALF)
            row["fail"] = int(bad[0]) if len(bad) else -1
            rows.append(row)
    n = len(rows)
    print("WHERE154: the %s half, %d answers that begin with a word; the first reading %s, the second %s" % (
        args.part, n, os.path.basename(args.first), os.path.basename(args.again)))
    for q in rows[:3]:
        print("  a line of a question: %r -> %r" % (q["ask"][-110:], q["p"]["obj"]))
    print("the first word of the answer stands among the candidates at %.1f %%; the point is read again at %.1f %%; "
          "the run of %d words holds it at %.1f %%" % (
              100 * np.mean([q["right"] > 0 for q in rows]), 100 * np.mean([q["looked"] for q in rows]), again.width,
              100 * np.mean([q["inrun"] for q in rows])))
    for name, label in (("one", "the first reading"), ("two", "both readings")):
        rk = np.array([q[name]["rank"] for q in rows])
        print("%s: the best right candidate is the first choice at %.1f %%, among the first 2: %.1f %%, 3: %.1f %%, "
              "5: %.1f %%, 10: %.1f %%, 20: %.1f %%" % ((label,) + tuple(
                  100 * np.mean((rk >= 0) & (rk < k)) for k in (1, 2, 3, 5, 10, 20))))
        miss = [q for q in rows if not q[name]["hit"] and q["right"] > 0]
        far = np.array([q[name]["far"] for q in miss])
        print("  the first choice is wrong and the word is on the page (%d): it stands 1 word from the right one at "
              "%.1f %%, 2-3 words: %.1f %%, 4-8: %.1f %%, 9-20: %.1f %%, farther: %.1f %%" % (
                  len(miss), 100 * np.mean(far == 1), 100 * np.mean((far >= 2) & (far <= 3)),
                  100 * np.mean((far >= 4) & (far <= 8)), 100 * np.mean((far >= 9) & (far <= 20)),
                  100 * np.mean(far > 20)))
        print("  the weight: of \"none of them\" %.3f on average (%.3f where the choice is right, %.3f where wrong); of "
              "the right candidates %.3f; of the first choice %.3f where right, %.3f where wrong" % (
                  np.mean([q[name]["none"] for q in rows]),
                  np.mean([q[name]["none"] for q in rows if q[name]["hit"]]),
                  np.mean([q[name]["none"] for q in rows if not q[name]["hit"]]),
                  np.mean([q[name]["mass"] for q in rows]),
                  np.mean([q[name]["topw"] for q in rows if q[name]["hit"]]),
                  np.mean([q[name]["topw"] for q in rows if not q[name]["hit"]])))
    print("by the first word of the question (answers; the first choice right with the first reading, with both; written)")
    kinds = collections.defaultdict(list)
    for q in rows:
        head = q["ask"].strip().split()
        word = head[0].lower().strip("\"'(") if head else ""
        kinds[word if word in ASK else "other"].append(q)
    for word, qs in sorted(kinds.items(), key=lambda kv: -len(kv[1])):
        print("  %-6s %5d  %5.1f %%  %5.1f %%  %5.1f %%" % (
            word, len(qs), 100 * np.mean([q["one"]["hit"] for q in qs]), 100 * np.mean([q["two"]["hit"] for q in qs]),
            100 * np.mean([q["written"] for q in qs])))
    print("by the number of candidates on the page (answers; the first choice right with both; written)")
    for lo, hi in ((0, 100), (100, 150), (150, 200), (200, 257)):
        qs = [q for q in rows if lo <= q["many"] < hi]
        if qs:
            print("  %3d..%3d  %5d  %5.1f %%  %5.1f %%" % (lo, hi - 1, len(qs), 100 * np.mean([q["two"]["hit"] for q in qs]),
                                                        100 * np.mean([q["written"] for q in qs])))
    hits = [q for q in rows if q["two"]["hit"]]
    print("of the %d answers whose first word both readings choose right, %.1f %% are written; of the %d others %.1f %%" % (
        len(hits), 100 * np.mean([q["written"] for q in hits]), n - len(hits),
        100 * np.mean([q["written"] for q in rows if not q["two"]["hit"]])))
    lost = [q for q in hits if not q["written"]]
    kind = collections.Counter()
    for q in lost:
        obj, f = q["p"]["obj"].encode(), q["fail"]
        first_len = len(obj.split(b" ")[0])
        if f < first_len:
            kind["in the first word"] += 1
        elif f == len(obj) - 1 and not P.IS_WORD[obj[f]]:
            kind["the last byte, not a letter"] += 1
        elif obj[f:f + 1] == b" " or (f > 0 and obj[f - 1:f] == b" "):
            kind["at the beginning of a later word (or the space before it)"] += 1
        else:
            kind["inside a later word"] += 1
    print("the first byte that fails, of the %d right choices that are not written: %s" % (
        len(lost), "; ".join("%s %.1f %%" % (k, 100 * v / max(len(lost), 1)) for k, v in kind.most_common())))
    for a, b in ((1, 1), (2, 3), (4, 99)):
        qs = [q for q in hits if a <= len(q["p"]["obj"].split()) <= b]
        if qs:
            print("  right choices, answers of %d..%d words: %d, written %.1f %%" % (a, b, len(qs), 100 * np.mean([q["written"] for q in qs])))


if __name__ == "__main__":
    main()
