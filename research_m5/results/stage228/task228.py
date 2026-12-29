"""A look before stage 228 (no rule; the test files of the tasks are not opened): other kinds of tasks done by reading
examples -- nothing is taught, not one weight.

Three tasks of sorting a text: TREC (the kind of a question, 6 kinds), AG News (the theme of a news item, 4 themes),
SST-2 (praise or blame, 2).  From the training file of a task 1000 texts are held out (the dev part of this look),
the rest is the memory.  A text is one vector -- the middle of the vectors of its words counted from the library
(stage 201, 900 MB of Wikipedia; with idf).  It gets the label
  centre    of the nearest middle of a label's examples
  near      of its nearest examples (16 at most, weighed by likeness)
  words     of its nearest examples by shared words alone (idf; no vectors) -- the search as a sorter
  both      near + words

    python -I -B task228.py TASKS_FOLDER
"""
import csv
import random
import os
import sys

import numpy as np

M5 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..") + "/"
sys.path.insert(0, M5 + "results/stage201")
import kind201 as K  # noqa: E402

D = sys.argv[1]
k = np.load(M5 + "results/stage201/data/vectors/counted-00900.npz")
order = np.argsort(k["ids"], kind="stable")
ids, vec, cnt = k["ids"][order], k["vec"][order].astype(np.float32), k["cnt"][order].astype(np.float64)
vec /= np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-6)
idf = np.log(cnt.sum() / cnt)
RARE = float(np.log(cnt.sum()))


def tasks():
    with open(D + "/trec_train.label", encoding="latin-1") as fh:
        rows = [line.rstrip("\n").split(" ", 1) for line in fh if line.strip()]
    yield "TREC (the kind of a question)", [(t, lab.split(":")[0]) for lab, t in rows]
    with open(D + "/ag_train.csv", encoding="utf-8", newline="") as fh:
        rows = [(r[1] + ". " + r[2], r[0]) for r in csv.reader(fh)]
    random.Random(228).shuffle(rows)
    yield "AG News (the theme of a news item)", rows[:21000]
    with open(D + "/sst2/train.tsv", encoding="utf-8") as fh:
        rows = [line.rstrip("\n").rsplit("\t", 1) for line in fh][1:]
    rows = [(t, lab) for t, lab in rows if len(t.split()) >= 5]
    random.Random(228).shuffle(rows)
    yield "SST-2 (praise or blame)", rows[:21000]


def read(texts):
    """A unit vector a text and its bag of words (id -> idf weight, unit length)."""
    out, bags = np.zeros((len(texts), vec.shape[1]), dtype=np.float32), []
    for i, w in enumerate(K.ids_of(texts)):
        at = np.minimum(np.searchsorted(ids, w), len(ids) - 1)
        ok = ids[at] == w
        r = at[ok]
        if len(r):
            v = (vec[r] * idf[r][:, None]).sum(0)
            out[i] = v / max(float(np.linalg.norm(v)), 1e-6)
        bag = {}
        for word, known, row in zip(w.tolist(), ok.tolist(), at.tolist()):
            bag[word] = float(idf[row]) if known else RARE
        norm = max(sum(x * x for x in bag.values()) ** 0.5, 1e-6)
        bags.append({word: x / norm for word, x in bag.items()})
    return out, bags


def votes(sims, labels, n_labels, most=16):
    """The label by the nearest examples: every one of the MOST nearest votes with its likeness."""
    out = np.zeros((sims.shape[0], n_labels))
    near = np.argsort(-sims, axis=1)[:, :most]
    for j in range(near.shape[1]):
        np.add.at(out, (np.arange(sims.shape[0]), labels[near[:, j]]), np.maximum(sims[np.arange(sims.shape[0]),
                                                                                          near[:, j]], 0.0))
    return out


for name, rows in tasks():
    random.Random(1228).shuffle(rows)
    names = sorted({lab for _, lab in rows})
    dev, mem = rows[:1000], rows[1000:]
    dv, dbags = read([t for t, _ in dev])
    dl = np.array([names.index(lab) for _, lab in dev])
    mv, mbags = read([t for t, _ in mem])
    ml = np.array([names.index(lab) for _, lab in mem])
    share = np.bincount(dl, minlength=len(names)).max() / len(dl)
    print("%s: %d labels, 1000 texts of the dev part, %d in the memory; the commonest label %.1f %%" % (
        name, len(names), len(mem), 100 * share))
    for size in (1, 4, 16, 64, 256, 0):
        got = {w: [] for w in ("centre", "near", "words", "both")}
        for seed in range(1 if size == 0 else 5):
            rnd = np.random.RandomState(seed)
            pick = []
            for c in range(len(names)):
                own = np.flatnonzero(ml == c)
                pick.extend(own if size == 0 else rnd.choice(own, min(size, len(own)), replace=False))
            pick = np.array(sorted(pick))
            v, lab = mv[pick], ml[pick]
            centre = np.stack([v[lab == c].mean(0) for c in range(len(names))])
            centre /= np.maximum(np.linalg.norm(centre, axis=1, keepdims=True), 1e-6)
            got["centre"].append(np.mean(np.argmax(dv @ centre.T, 1) == dl))
            sims = dv @ v.T
            near = votes(sims, lab, len(names))
            got["near"].append(np.mean(np.argmax(near, 1) == dl))
            index = {}
            for j, p in enumerate(pick):
                for word, x in mbags[p].items():
                    index.setdefault(word, []).append((j, x))
            over = np.zeros((len(dev), len(pick)), dtype=np.float32)
            for i, bag in enumerate(dbags):
                for word, x in bag.items():
                    for j, y in index.get(word, ()):
                        over[i, j] += x * y
            words = votes(over, lab, len(names))
            got["words"].append(np.mean(np.argmax(words, 1) == dl))
            both = near / np.maximum(near.sum(1, keepdims=True), 1e-6) + words / np.maximum(
                words.sum(1, keepdims=True), 1e-6)
            got["both"].append(np.mean(np.argmax(both, 1) == dl))
        print("  %-22s " % ("%d examples a label:" % size if size else "the whole memory:") + ", ".join(
            "%s %.1f" % (w, 100 * np.mean(x)) for w, x in got.items()), flush=True)
