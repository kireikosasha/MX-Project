"""A look before stage 224: signatures of 256 questions for the four skills, five kinds, no answer read.

The questions of stage 218 and the pages of stage 222.  The signature of a skill is counted from the first 256
questions of its school and the pages over them; the home keeps its 3000 questions or takes 256 too.  Asked: the dev
parts and the school questions after the first 3000 (the design questions of stage 222).

    python look-few.py RESULTS PAGES
"""
import os
import sys

import numpy as np

R = sys.argv[1]
os.environ["MX_RESULTS"] = R
sys.path.insert(0, os.path.join(R, "stage222"))
import page222 as P  # noqa: E402

KINDS, SIGN, NAME, NONE = P.KINDS, P.SIGN, P.NAME, P.NONE


class Few(P.Route):
    def __init__(self, questions, pages, home, few):
        super().__init__(questions, pages)
        asked = set(self.page[np.isin(self.role, ("dev", "test"))].tolist())
        self.sign_q = [self.school[k][:home if k == "home" else few] for k in KINDS]
        self.sign_p = []
        for q in self.sign_q:
            own = np.unique(self.page[q])
            self.sign_p.append(np.array([p for p in own.tolist() if p not in asked], dtype=np.int64))
        self.logq = self.counts(self.gq, self.sign_q)
        self.logp = self.counts(self.gp, self.sign_p)


q = os.path.join(R, "stage218/data/questions.npz")
print("the design questions (the dev parts and the schools after the first %d), the share that goes to the own file"
      % SIGN)
print("  %-40s %s %7s   %s" % ("", " ".join("%7s" % k for k in KINDS), "middle", "home keeps of drop, bio (dev)"))
for home, few in ((3000, 3000), (3000, 256), (1000, 256), (256, 256), (3000, 64), (3000, 1024)):
    r = Few(q, sys.argv[2], home, few)
    held = {k: np.concatenate([r.at(k, "dev"), r.school[k][SIGN:]]) for k in KINDS}
    for w in (20.0, 40.0, 80.0):
        each = [100.0 * float((r.route(held[k], w) == i).mean()) for i, k in enumerate(KINDS)]
        none = [100.0 * float((r.route(r.at(c, "dev"), w) == 0).mean()) for c in NONE]
        print("  %-40s %s %7.1f   %s" % ("home %d, skills %d (%s pages), weight %g" % (
            home, few, "/".join(str(len(p)) for p in r.sign_p), w), " ".join("%7.1f" % v for v in each),
            float(np.mean(each)), " ".join("%.0f" % v for v in none)))
