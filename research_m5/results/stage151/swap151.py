"""A check for the notebook: the pointers were taught on states of the cell that read with the library of 8.12 GB;
here they read, unchanged, the dev half of the real questions from states made with the library of 900 MB.  Only the
dev half is scored.

    python3 ../stage144/states144.py --keep CELL --out STATES --text ../stage145/data/school8 \
        --cache ../stage145/data/cache-school --foreign ../stage145/data/tables/size-00900 --split valid
    python3 ../stage146/point146.py read --counts ../stage146/data/word-counts.npz --states STATES \
        --head ../stage146/data/heads/seek-squad.pt --out SEEK.npy
    python3 ../stage148/point148.py read --first ../stage146/data/heads/seek-squad.pt \
        --again ../stage148/data/heads/again-squad.pt --counts ../stage146/data/word-counts.npz --states STATES \
        --out AGAIN.npy
    python3 swap151.py --states STATES --seek SEEK.npy --again AGAIN.npy
"""
import argparse
import json
import os
import sys

import numpy as np

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for stage in ("stage146", "stage145", "stage144"):
    sys.path.insert(0, os.path.join(R, stage))
import decide144  # noqa: E402
import states144  # noqa: E402
from decide145 import line_of, show  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", required=True, help="the kept states of the dev half made with the small library")
    ap.add_argument("--seek", required=True, help="the reading of seek-squad from those states")
    ap.add_argument("--again", required=True, help="the reading of again-squad from those states")
    args = ap.parse_args()
    with open(R + "/stage145/data/school-probes.jsonl") as fh:
        probes = [p for p in map(json.loads, fh) if p["split"] == "valid" and p["part"] == "dev"]
    every = [(p["uuid"], p["cond"]) for p in probes]
    big = states144.load(R + "/stage145/data/states/squad-valid")
    small = states144.load(args.states)
    print("the dev half of the real questions, %d answers; all bytes of the text: the cell with 8.12 GB %.4f bits, "
          "with 900 MB %.4f" % (len(probes), big.bits, small.bits))
    for label, ll in (("the cell alone, 8.12 GB", big.ll), ("the cell alone, 900 MB", small.ll),
                      ("seek-squad, 8.12 GB", np.load(R + "/stage146/data/ll/seek-squad.squad-valid.npy")),
                      ("seek-squad, 900 MB", np.load(args.seek)),
                      ("again-squad, 8.12 GB", np.load(R + "/stage148/data/ll/again-squad.squad-valid.npy")),
                      ("again-squad, 900 MB", np.load(args.again))):
        print(show(label, line_of(decide144.sums_of(ll, probes), every)))


main()
