"""Stage 146, a look after the run: where the first choice of the pointer stands when an answer begins (the dev
half): at the beginning of the answer in the paragraph, inside the answer, just before or after it, elsewhere in the
same sentence, in another sentence, in the questions below the paragraph.

    python choice146.py data/heads/seek-squad.pt
"""
import json
import os
import re
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
import point146  # noqa: E402
from point146 import states144  # noqa: E402

head_path = sys.argv[1]
torch.set_num_threads(1)
text = bytes(np.memmap(R + "/stage145/data/school8", dtype=np.uint8, mode="r")[90 * 10 ** 6:91 * 10 ** 6])
probes = [p for p in map(json.loads, open(R + "/stage145/data/school-probes.jsonl"))
          if p["split"] == "valid" and p["part"] == "dev" and point146.IS_WORD[p["obj"].encode()[0]]]
points = states144.load(R + "/stage145/data/states/squad-valid")
words = point146.Words(points, point146.counts_of(R + "/stage146/data/word-counts.npz"))
head, _ = point146.head_of(head_path)
where = {int(a): i for i, a in enumerate(points.at)}
MARK = b'<text xml:space="preserve">'
WORD = re.compile(rb"[0-9A-Za-z\x80-\xff]+")
kinds = ["the beginning of the answer", "inside the answer", "1-3 words before the answer", "1-3 words after the answer",
         "the same sentence", "another sentence of the paragraph", "the questions below the paragraph",
         "the answer is not in the paragraph as written"]
count = {k: 0 for k in kinds}
by_len = {}
rank_hits = np.zeros(5)
mass = np.zeros(3)  # none, exact starts, the rest
order = sorted(range(len(probes)), key=lambda i: probes[i]["at"])
examples = []
with torch.no_grad():
    for s in range(0, len(order), 64):
        part = order[s:s + 64]
        pts = np.array([where[probes[i]["at"]] for i in part])
        logw, cand, there, lead, clen = point146.weights_of(head, points, words, pts)
        w = np.exp(np.asarray(logw, dtype=np.float64))
        for b, i in enumerate(part):
            p = probes[i]
            ans = p["obj"].encode()
            a = p["at"]
            start = text.rfind(MARK, 0, a) + len(MARK)
            end = text.find(b"\n\n", start)
            occ = [m.start() + start for m in re.finditer(re.escape(ans), text[start:end])]
            pos_of = points.at[points.words[np.minimum(cand[b], len(points.words) - 1)]]
            wc = np.where(there[b], w[b, 1:], 0.0)
            ranked = np.argsort(-wc)
            top = int(pos_of[ranked[0]])
            L = "one word" if len(p["obj"].split()) == 1 else "two or three words" if len(p["obj"].split()) <= 3 else "four words and more"
            if not occ:
                k = kinds[7]
            else:
                starts = set(occ)
                exact = np.array([int(x) in starts for x in pos_of]) & there[b]
                mass += (w[b, 0], wc[exact].sum(), wc[~exact].sum())
                for r, n in enumerate((1, 2, 3, 5, 8)):
                    rank_hits[r] += bool(exact[ranked[:n]].any())
                near = min(occ, key=lambda o: abs(o - top))
                if top in starts:
                    k = kinds[0]
                elif near < top < near + len(ans):
                    k = kinds[1]
                elif top >= end:
                    k = kinds[6]
                else:
                    lo, hi = (top, near) if top < near else (near + len(ans), top)
                    between = text[lo:hi]
                    n = len(WORD.findall(between)) - (0 if top < near else 0)
                    if top < near and n <= 3:
                        k = kinds[2]
                    elif top > near and n <= 2:  # the words strictly between the end of the answer and the choice
                        k = kinds[3]
                    elif re.search(rb"[.!?][\"')\]]*\s", between) is None:
                        k = kinds[4]
                    else:
                        k = kinds[5]
                if k != kinds[0] and len(examples) < 40 and s % 256 == 0:
                    ctx = text[max(start, min(top, near) - 60):min(end, max(top, near + len(ans)) + 60)]
                    examples.append((k, p["obj"], text[top:top + 24].split(b" ")[0].decode("utf-8", "replace"),
                                     text[text.rfind(b"\n", 0, a) + 1:a].decode("utf-8", "replace")[:110]))
            count[k] += 1
            by_len.setdefault(L, {x: 0 for x in kinds})[k] += 1
N = len(probes)
print("%s, the dev half, %d answers that begin with a word: where the first choice stands" % (os.path.basename(head_path), N))
for k in kinds:
    print("  %-46s %5.1f %%" % (k, 100 * count[k] / N))
for L, d in by_len.items():
    n = sum(d.values())
    print("  %s (%d): %s" % (L, n, "; ".join("%s %.1f %%" % (k, 100 * v / n) for k, v in d.items() if v)))
found = N - count[kinds[7]]
print("  the beginning of the answer is among the first 1, 2, 3, 5, 8 choices at %s %% (of the %d answers found in the paragraph)" % (
    ", ".join("%.1f" % (100 * h / found) for h in rank_hits), found))
print("  the weight: 'none of them' %.3f, the beginnings of the answer %.3f, other words %.3f" % tuple(mass / found))
for e in examples[:30]:
    print("   [%s] answer %r, chosen %r  <- %s" % e)
