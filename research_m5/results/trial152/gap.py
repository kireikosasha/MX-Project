"""A look: how the readings do on the questions of the taught pages against the dev half (the test half is not
read).  For the first reading seek-squad alone and with a second reader on top.

    python gap.py [--vectors FILE] NAME=HEAD [NAME=HEAD ...]
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "..")
heads = [a.split("=", 1) for a in sys.argv[1:] if "=" in a]
sys.argv = [a for a in sys.argv if "=" not in a]
sys.path.insert(0, HERE)
import point152 as T  # noqa: E402  (takes --vectors from the arguments)
from point152 import P, Q  # noqa: E402

QA, QS = Q.Again, Q.second_reading
torch.set_num_threads(2)
counts = P.counts_of(R + "/stage146/data/word-counts.npz")


def text_of(folder, cache):
    points = Q.states144.load(folder)
    return points, Q.load(cache), None, P.Words(points, counts)


rows = [json.loads(line) for line in open(R + "/stage145/data/school-probes.jsonl")]
parts = (("the taught pages", text_of(R + "/stage145/data/states/squad-school", HERE + "/data/cache/squad.squad-school.npz"),
          [p for p in rows if p["split"] == "test" and p.get("part") == "taught" and p["in_passage"]]),
         ("the dev half", text_of(R + "/stage145/data/states/squad-valid", HERE + "/data/cache/squad.squad-valid.npz"),
          [p for p in rows if p["split"] == "valid" and p.get("part", "dev") == "dev" and p["in_passage"]]))
for name, text, probes in parts:
    w, b, _ = Q.score(text[1]["out"], probes)
    print("%s, %d answers: the first reading alone: written %.1f %%, an answer costs %.2f bits" % (name, len(probes), w, b), flush=True)
for label, path in heads:
    vectors = "vd" in torch.load(path, weights_only=True, map_location="cpu")["shape"]
    Q.Again, Q.second_reading = (T.Again, T.second_reading) if vectors else (QA, QS)
    again, k = Q.again_of(path)
    for name, text, probes in parts:
        w, b, _ = Q.score(Q.read_again(again, text), probes)
        one, two, looks = Q.first_choice(again, text, probes)
        print("%s (epoch %s) on %s: written %.1f %%, an answer costs %.2f bits, the first choice is right at %.1f %% "
              "(the first reading alone %.1f %%; the pointer looks at %.1f %% of the answers)" % (
                  label, k.get("epoch"), name, w, b, two, one, looks), flush=True)
