"""The dev half read by a trial head of point151.py: written answers, bits an answer, and at how many answers the
candidate with the most weight is the first word of the answer (the measure of point146.look).

    python look151.py [--shape] [--sentence] [--vectors FILE] HEAD
"""
import os
import sys

import numpy as np
import torch

head_path = sys.argv[-1]
sys.argv = sys.argv[:-1]
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import point151 as T  # noqa: E402
from point151 import P  # noqa: E402

P.nf_of, P.search = T.nf_of, T.search
torch.set_num_threads(1)
R = os.path.join(HERE, "..")
points = P.states144.load(R + "/stage145/data/states/squad-valid")
words = P.Words(points, P.counts_of(R + "/stage146/data/word-counts.npz"))
probes = P.dev_probes(R + "/stage145/data/school-probes.jsonl")
head, k = P.head_of(head_path)
out = P.with_head(points, words, head)
segs = [np.asarray(out[p["at"]:p["at"] + p["length"]]) for p in probes]
score = dict(written=100.0 * float(np.mean([bool((s > P.HALF).all()) for s in segs])),
             bits=float(np.mean([-s.sum() / P.LN2 for s in segs])), answers=len(probes))
seen = P.look(head, points, words, probes)
first = 100.0 * float(np.mean([seen[(p["uuid"], p["cond"])][2] for p in probes]))
wordy = [p for p in probes if P.IS_WORD[p["obj"].encode()[0]]]  # the base of decide146.py
first_wordy = 100.0 * float(np.mean([seen[(p["uuid"], p["cond"])][2] for p in wordy]))
none = float(np.mean([seen[(p["uuid"], p["cond"])][0] for p in probes]))
right = float(np.mean([seen[(p["uuid"], p["cond"])][1] for p in probes]))
by = {}
for p in probes:
    n = len(p["obj"].split())
    by.setdefault("one word" if n == 1 else "two or three" if n <= 3 else "four and more", []).append(p)


def part(ps):
    w = [bool((np.asarray(out[p["at"]:p["at"] + p["length"]]) > P.HALF).all()) for p in ps]
    return 100.0 * float(np.mean(w))


print("LOOK151 %s (epoch %s, %d weights), the dev half, %d answers: written %.1f %%, an answer costs %.2f bits, the "
      "first choice is the first word of the answer at %.1f %% (at %.1f %% of the %d answers that begin with a word); the weight of 'none of them' %.3f, of the first word "
      "of the answer %.3f; written by length: %s" % (
          head_path.split("/")[-1], k.get("epoch"), sum(p.numel() for p in head.parameters()), score["answers"],
          score["written"], score["bits"], first, first_wordy, len(wordy), none, right,
          ", ".join("%.1f %% of %s (%d)" % (part(ps), name, len(ps)) for name, ps in by.items())))
