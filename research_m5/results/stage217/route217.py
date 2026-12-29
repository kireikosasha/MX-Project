"""Stage 217: a route without weights.

Stage 210: a skill is a file -- the reader of the device taught further on the questions of one other set (nq-all,
hotpot-all) reads its set as well as a reader of a school of several sets, but the device could not choose between
its files: the route by the confidence of the readers lost the home and did not find the skill.  Here the route is
counted, not taught.  Every file of a reader carries a signature: the middle of the descriptions of the first SIGN
questions of its school.  A question goes to the reader whose signature is the nearest; no weight is taught, and no
reader is asked before the choice.

A question is described by what the device without a net sees of its words (enc208.py of stage 208), in the middle
over the words of the question:

    words     100 numbers: the vector of a word counted from the library (stage 201), of the length 1; zeros for a
              word with no vector
    shape     12 numbers: the look of a word (a capital first, digits ...)
    letters   104 numbers: the hashed runs of the bytes of a word
    signs     36 numbers: how many times each sign stands in the question, for a word of it
    length    1 number: the words of the question, of 32

and a signature is the middle of these numbers (and their spread).  The second kind of signature counts instead of
averaging (the laws bayes:TOP:ORDER:ALPHA): a question is a line of tokens -- a word that is among the TOP most
frequent words of the library (stage 146: the counts of the first 90 MB of enwik8) stands as it is written, any
other word is replaced by its look (#Cap, #CAPS, #num, #year, #word), every sign is a token, and the line has a
beginning and an end; the signature is how many times every run of 1..ORDER tokens (and the length of the line)
stands in the questions of the school, put by a hash into 32768 counters, and a question goes to the file under
whose counts it is the most likely (ALPHA is added to every counter).  Counts and middles; no descent.

    python -I route217.py describe --out questions.npz
    python -I route217.py decide --questions questions.npz --part dev --law law.json      (chooses the law)
    python -I route217.py decide --questions questions.npz --part test --law law.json     (reads the rules)

The law (what of the question is looked at, and what "the nearest" is) is chosen on the design questions only: the
dev parts of the home and of the two sets with a skill, and the questions of the three schools that stand after the
first SIGN ones -- the law under which the largest share of them goes to the file of their kind, in the middle of
the three kinds and of two sizes of a signature (SIGN and SMALL questions).  The test parts are read with the law
the dev run wrote down.
"""
import argparse
import gzip
import json
import math
import os
import re
import sys
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.environ.get("MX_RESULTS") or os.path.join(HERE, "..")
S = os.environ.get("MX_SCRATCH", "")
for _d in ("stage188", "stage208"):
    sys.path.insert(0, os.path.join(R, _d))
from decide188 import SETS, chance, pct, rows, scores_of  # noqa: E402  (it puts stage 175 on the path)

DESCS = (("words", 100), ("look", 216), ("all", 253))
LAWS = ("cos", "centred", "scaled", "gauss", "near9")
BAYES = tuple("bayes:%d:%d:%s" % (t, n, a) for t in (100, 300, 1000, 3000) for n in (2, 3) for a in ("1.0", "0.1"))
SPECS = tuple((d, w) for d, _ in DESCS for w in LAWS) + tuple(("tokens", w) for w in BAYES)
BUCKETS = 1 << 15
TOKEN = re.compile(rb"[0-9A-Za-z\x80-\xff]+|[^\s0-9A-Za-z\x80-\xff]")
MIX = 0x9E3779B97F4A7C15
HOLD = ("home", "nq", "hotpot")  # the kinds the device has a file for
READER = {"home": "blind", "nq": "nq-all", "hotpot": "hotpot-all"}
FIVE = tuple(short for short, _, _ in SETS)
MORE = (("news", "NewsQA"), ("duorc", "DuoRC.ParaphraseRC"), ("race", "RACE"), ("textbook", "TextbookQA"))
TEN = ("home",) + FIVE + tuple(short for short, _ in MORE)
NAME = {short: name for short, name, _ in SETS}
NAME.update(dict(MORE))
NAME["home"] = "SQuAD (home)"
SIGN, SMALL, TAIL, LAST = 3000, 256, 2000, 300
PAYS, BESIDE, ENOUGH, TEN_HOLDS, TEN_FAILS = 2.0, 1.0, 1.0, 90.0, 75.0
WORD = re.compile(rb"[0-9A-Za-z\x80-\xff]+")


def unique(seq):
    seen = set()
    return [u for u in seq if not (u in seen or seen.add(u))]


def mrqa(path, wanted=None):
    """The questions of a file of MRQA in the order of the file: (qid, question); only the wanted ones, and the
    reading stops when all of them are found."""
    left = set(wanted) if wanted is not None else None
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            for qa in row.get("qas", ()):
                if left is None:
                    yield qa["qid"], qa["question"]
                elif qa["qid"] in left:
                    left.discard(qa["qid"])
                    yield qa["qid"], qa["question"]
            if left is not None and not left:
                return


def squad(path):
    with open(path) as fh:
        data = json.load(fh)["data"]
    return {qa["id"]: qa["question"] for page in data for par in page["paragraphs"] for qa in par["qas"]}


def describe(args):
    import enc208
    import point146

    out = []  # (kind, role, uuid, question)

    def school(kind, probes, texts):
        ids = unique(p["uuid"] for p in rows(probes) if p["split"] == "test")
        missing = [u for u in ids if u not in texts]
        assert not missing, (kind, len(missing))
        out.extend((kind, "school", u, texts[u]) for u in ids)

    school("home", os.path.join(R, "stage164/data/shuf-probes.jsonl"), squad(os.path.join(args.squad, "train-v1.1.json")))
    for kind, n, name in (("nq", 1, "NaturalQuestionsShort"), ("hotpot", 2, "HotpotQA")):
        probes = os.path.join(R, "stage210/data/more-probes-%d.jsonl" % n)
        want = set(p["uuid"] for p in rows(probes))
        school(kind, probes, dict(mrqa(os.path.join(args.mrqa, "train", name + ".jsonl.gz"), want)))
    dev = squad(os.path.join(args.squad, "dev-v1.1.json"))
    for p in rows(os.path.join(R, "stage162/data/alone-probes.jsonl")):
        out.append(("home", p["part"], p["uuid"], dev[p["uuid"]]))
    part = {}
    for n in (1, 2):
        for p in rows(os.path.join(R, "stage188/data/other-probes-%d.jsonl" % n)):
            part[p["uuid"]] = (p["cond"], p["part"])
    for short, name, _ in SETS:
        found = 0
        for qid, q in mrqa(os.path.join(args.mrqa, name + ".jsonl.gz")):
            cond, role = part.get(qid, (short, "spare"))
            assert cond == short, (qid, cond, short)
            found += role != "spare"
            out.append((short, role, qid, q))
        assert found == sum(c == short for c, _ in part.values()), (short, found)
    for short, name in MORE:
        qs = list(mrqa(os.path.join(args.mrqa, name + ".jsonl.gz")))
        for i, (qid, q) in enumerate(qs):
            out.append((short, "last" if i >= len(qs) - LAST else "spare", qid, q))

    # the words of all the questions: every different one once
    seen, per, signs, length = {}, [], [], []
    marks = len(enc208.MARKS) + 1
    for _, _, _, q in out:
        b = q.encode("utf-8")
        ws = [m.group() for m in WORD.finditer(b) if len(m.group()) <= point146.MAXLEN]
        per.append([seen.setdefault(w, len(seen)) for w in ws])
        x = np.frombuffer(b, dtype=np.uint8)
        gaps = x[~point146.IS_WORD[x]]
        signs.append(np.bincount(enc208.BUCKET[gaps], minlength=marks)[:marks] / max(1, len(ws)))
        length.append(min(len(ws), 32) / 32.0)
    words = sorted(seen, key=seen.get)
    table = np.zeros((len(words), 216), dtype=np.float32)
    k = np.load(args.vectors)
    order = np.argsort(k["ids"], kind="stable")
    ids = k["ids"][order]
    buf = np.frombuffer(b"".join(words), dtype=np.uint8)
    run = np.array([len(w) for w in words], dtype=np.int64)
    at = np.concatenate([[0], np.cumsum(run)[:-1]])
    own = point146.word_ids(buf, at, run)
    pos = np.minimum(np.searchsorted(ids, own), len(ids) - 1)
    hit = ids[pos] == own
    vec = k["vec"][order[pos[hit]]].astype(np.float32)
    table[hit, :100] = vec / np.maximum(np.sqrt((vec * vec).sum(1, keepdims=True)), 1e-6)
    for i, w in enumerate(words):
        table[i, 100:112] = enc208.shape_of(w)
        table[i, 112:] = enc208.letters_of(w)
    desc = np.zeros((len(out), 253), dtype=np.float32)
    for i, ws in enumerate(per):
        if ws:
            desc[i, :216] = table[ws].mean(0)
        desc[i, 216:252] = signs[i]
        desc[i, 252] = length[i]
    # the tokens of every question: a word as it is written, its place among the words of the library by how often
    # it stands there, its look; a sign; a mark at the beginning and at the end
    counts = np.load(args.counts)
    by = np.argsort(-counts["cnt"].astype(np.int64), kind="stable")
    place = np.empty(len(by), dtype=np.int64)
    place[by] = np.arange(len(by))
    srt = np.argsort(counts["uniq"], kind="stable")
    sorted_ids = counts["uniq"][srt]
    lines, known = [], {}
    for _, _, _, q in out:
        lines.append(TOKEN.findall(q.encode("utf-8")))
        for t in lines[-1]:
            if point146.IS_WORD[t[0]]:
                known.setdefault(t[:point146.MAXLEN], len(known))
    cut = sorted(known, key=known.get)
    buf = np.frombuffer(b"".join(cut), dtype=np.uint8)
    run = np.array([len(w) for w in cut], dtype=np.int64)
    at = np.concatenate([[0], np.cumsum(run)[:-1]])
    own = point146.word_ids(buf, at, run)
    pos = np.minimum(np.searchsorted(sorted_ids, own), len(sorted_ids) - 1)
    rank_of = np.where(sorted_ids[pos] == own, place[srt[pos]], 1 << 40)

    def look(w):
        if w.isdigit():
            return b"#year" if len(w) == 4 else b"#num"
        if w[:1].isupper():
            return b"#CAPS" if len(w) > 1 and w.isupper() else b"#Cap"
        return b"#word"

    tok, rank, looks, tok_at = [], [], [], [0]
    for line in lines:
        tok.append(1)
        rank.append(-1)
        looks.append(1)
        for t in line:
            word = bool(point146.IS_WORD[t[0]])
            tok.append(zlib.crc32(t) + 16)
            rank.append(int(rank_of[known[t[:point146.MAXLEN]]]) if word else -1)
            looks.append(zlib.crc32(look(t)) + 16 if word else tok[-1])
        tok.append(2)
        rank.append(-1)
        looks.append(2)
        tok_at.append(len(tok))
    np.savez(args.out, kind=np.array([o[0] for o in out]), role=np.array([o[1] for o in out]),
             uuid=np.array([o[2] for o in out]), vec=desc, tok=np.array(tok, dtype=np.int64),
             rank=np.array(rank, dtype=np.int64), look=np.array(looks, dtype=np.int64),
             tok_at=np.array(tok_at, dtype=np.int64))
    print("ROUTE217 describe: %d questions, %d different words (%.1f %% of them have a counted vector; a word of a "
          "question has one at %.1f %% of the places); %d tokens, a word is among the 1000 most frequent words of "
          "the library at %.1f %% of the places; kept in %s" % (
              len(out), len(words), 100 * hit.mean(), 100 * np.mean([hit[w] for ws in per for w in ws]), len(tok),
              100 * np.mean([r < 1000 for r in rank if r >= 0]), args.out))
    for kind in TEN:
        got = {}
        for o in out:
            if o[0] == kind:
                got[o[1]] = got.get(o[1], 0) + 1
        print("  %-22s %s" % (NAME[kind] + ":", ", ".join("%s %d" % kv for kv in sorted(got.items()))))


def unit(a):
    return a / np.maximum(np.sqrt((a * a).sum(-1, keepdims=True)), 1e-9)


def fitted(law, schools):
    """schools: the descriptions of the school questions of every file.  Returns score(Q) -> [questions, files]:
    the larger, the nearer.  Nothing is taught: middles, spreads and the school questions themselves."""
    schools = [np.asarray(s, dtype=np.float64) for s in schools]
    sig = np.stack([s.mean(0) for s in schools])
    if law == "cos":
        return lambda q: unit(q) @ unit(sig).T
    if law == "centred":
        c = sig.mean(0)
        return lambda q: unit(q - c) @ unit(sig - c).T
    var = np.stack([s.var(0) for s in schools])
    pooled = var.mean(0)
    scale = np.sqrt(pooled + 1e-4)
    if law == "scaled":
        return lambda q: -(((q[:, None, :] - sig[None]) / scale) ** 2).sum(2)
    if law == "gauss":
        v = var + 0.1 * pooled + 1e-4
        return lambda q: -((q[:, None, :] - sig[None]) ** 2 / v[None] + np.log(v)[None]).sum(2)
    assert law == "near9", law
    z = np.concatenate([s / scale for s in schools])
    label = np.concatenate([np.full(len(s), i) for i, s in enumerate(schools)])
    zz = (z * z).sum(1)

    def score(q):
        out = np.zeros((len(q), len(schools)))
        for s in range(0, len(q), 256):
            a = q[s:s + 256] / scale
            d = (a * a).sum(1)[:, None] + zz[None] - 2 * a @ z.T
            k = min(9, d.shape[1])
            near = np.argpartition(d, k - 1, axis=1)[:, :k]
            for i in range(len(a)):
                out[s + i] = np.bincount(label[near[i]], minlength=len(schools))
                for j in range(len(schools)):  # a tie goes to the file with the nearest question
                    out[s + i, j] -= 1e-6 * d[i, label == j].min()
        return out
    return score


class Grams:
    """The runs of tokens of every question, hashed: what the laws bayes:TOP:ORDER:ALPHA count."""

    def __init__(self, z):
        self.tok, self.rank, self.look, self.at = z["tok"], z["rank"], z["look"], z["tok_at"]
        self.owner = np.repeat(np.arange(len(self.at) - 1), np.diff(self.at))
        self.cache = {}

    def feats(self, top, order):
        if (top, order) not in self.cache:
            ids = np.where(self.rank < top, self.tok, self.look).astype(np.uint64)
            n, m = len(ids), np.diff(self.at)
            owners = [np.arange(len(m))]
            hashes = [(np.minimum(m // 3, 12) + 7).astype(np.uint64) * np.uint64(MIX)]  # the length of the line
            h = np.zeros(n, dtype=np.uint64)
            for j in range(order):
                nxt = np.zeros(n, dtype=np.uint64)
                nxt[:n - j] = ids[j:]
                h = h * np.uint64(MIX) + nxt + np.uint64(j + 1)
                ok = np.zeros(n, dtype=bool)
                ok[:n - j] = self.owner[:n - j] == self.owner[j:]
                owners.append(self.owner[ok])
                hashes.append(h[ok])
            f, o = np.concatenate(hashes), np.concatenate(owners)
            f = ((f ^ (f >> np.uint64(29))) % np.uint64(BUCKETS)).astype(np.int64)
            srt = np.argsort(o, kind="stable")
            o, f = o[srt], f[srt]
            self.cache[(top, order)] = (f, np.searchsorted(o, np.arange(len(m) + 1)))
        return self.cache[(top, order)]

    def take(self, top, order, idx):
        """The hashed runs of the questions idx, and which of them (0..len(idx)-1) every run belongs to."""
        f, start = self.feats(top, order)
        lens = start[idx + 1] - start[idx]
        first = np.concatenate([[0], np.cumsum(lens)[:-1]])
        pos = np.repeat(start[idx] - first, lens) + np.arange(int(lens.sum()))
        return f[pos], np.repeat(np.arange(len(idx)), lens)

    def route(self, law, schools, asked):
        _, top, order, alpha = law.split(":")
        top, order, alpha = int(top), int(order), float(alpha)
        logp = []
        for idx in schools:
            c = np.bincount(self.take(top, order, idx)[0], minlength=BUCKETS).astype(np.float64)
            logp.append(np.log((c + alpha) / (c.sum() + alpha * BUCKETS)))
        f, o = self.take(top, order, asked)
        return np.stack([np.bincount(o, weights=lp[f], minlength=len(asked)) for lp in logp], 1).argmax(1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("describe")
    d.add_argument("--out", required=True)
    d.add_argument("--squad", default=os.path.join(S, "squad_dl"))
    d.add_argument("--mrqa", default=os.path.join(S, "mrqa_dl"))
    d.add_argument("--vectors", default=os.path.join(R, "stage201/data/vectors/counted-00900.npz"))
    d.add_argument("--counts", default=os.path.join(R, "stage146/data/word-counts.npz"))
    c = sub.add_parser("decide")
    c.add_argument("--questions", required=True)
    c.add_argument("--part", required=True, choices=("dev", "test"))
    c.add_argument("--law", required=True, help="dev: the chosen law is written here; test: it is read from here")
    c.add_argument("--answers", default=os.path.join(R, "stage210/data/answers"))
    c.add_argument("--mixed", default=os.path.join(R, "stage199/data/answers"))
    args = ap.parse_args()
    if args.cmd == "describe":
        return describe(args)

    z = np.load(args.questions)
    kind, role, uuid, vec = z["kind"], z["role"], z["uuid"], z["vec"].astype(np.float64)

    def at(k, *roles):
        return np.flatnonzero((kind == k) & np.isin(role, roles))

    school = {k: at(k, "school") for k in HOLD}
    width = dict(DESCS)
    grams = Grams(z)

    def route(desc, law, sign, asked, kinds=HOLD, pools=None):
        """Which file every asked question goes to: the signatures are the first `sign` questions of the pools."""
        pools = pools or school
        if desc == "tokens":
            return grams.route(law, [pools[k][:sign] for k in kinds], asked)
        w = width[desc]
        score = fitted(law, [vec[pools[k][:sign], :w] for k in kinds])
        return score(vec[asked, :w]).argmax(1)

    design = {k: {"dev": at(k, "dev"), "tail": school[k][SIGN:SIGN + TAIL]} for k in HOLD}
    print("Stage 217: a route without weights -- every file of a reader carries the middle of the descriptions of the "
          "first %d questions of its school, and a question goes to the file whose signature is the nearest" % SIGN)
    print("  the schools: %s; the design questions (the dev parts and the questions of the schools after the first "
          "%d): %s" % (", ".join("%s %d questions" % (NAME[k], len(school[k])) for k in HOLD), SIGN,
                       ", ".join("%s %d and %d" % (NAME[k], len(design[k]["dev"]), len(design[k]["tail"]))
                                 for k in HOLD)))

    def right_share(desc, law, sign, kinds=HOLD, pools=None, asked=None):
        """For every kind the share of its questions that go to its own file; and their middle."""
        asked = asked or {k: np.concatenate([design[k]["dev"], design[k]["tail"]]) for k in kinds}
        each = [100 * float((route(desc, law, sign, asked[k], kinds, pools) == i).mean()) for i, k in enumerate(kinds)]
        return each, float(np.mean(each))

    if args.part == "dev":
        print()
        print("  the laws on the design questions: the share of the questions of a kind that go to the file of the "
              "kind (the dev part / the tail of the school) with signatures of %d questions, the middle of the three "
              "kinds over both; the same middle with signatures of %d questions; the middle of the two" % (SIGN, SMALL))
        print("    %-8s %-18s %s   three kinds   with %d    middle" % (
            "looks at", "nearest", "  ".join("%22s" % NAME[k] for k in HOLD), SMALL))
        best = None
        for desc, law in SPECS:
            cells = []
            for i, k in enumerate(HOLD):
                a = 100 * float((route(desc, law, SIGN, design[k]["dev"]) == i).mean())
                b = 100 * float((route(desc, law, SIGN, design[k]["tail"]) == i).mean())
                cells.append("%10.1f /%10.1f" % (a, b))
            mid, few = right_share(desc, law, SIGN)[1], right_share(desc, law, SMALL)[1]
            both = (mid + few) / 2
            print("    %-8s %-18s %s   %10.2f %10.2f %9.2f" % (desc, law, "  ".join(cells), mid, few, both))
            if best is None or both > best[0] + 1e-9:
                best = (both, desc, law, mid, few)
        with open(args.law, "w") as fh:
            json.dump({"desc": best[1], "law": best[2], "sign": SIGN, "small": SMALL, "design": best[3],
                       "design-small": best[4]}, fh)
        print("  chosen (the highest middle of the two sizes of a signature; the first of equal ones): looks at %s, "
              "the nearest by %s -- %.2f %% with %d questions, %.2f %% with %d; written to %s" % (
                  best[1], best[2], best[3], SIGN, best[4], SMALL, os.path.basename(args.law)))
    with open(args.law) as fh:
        chosen = json.load(fh)
    desc, law = chosen["desc"], chosen["law"]
    assert chosen["sign"] == SIGN and chosen["small"] == SMALL
    if args.part == "test":
        print("  the law (chosen on the design questions): looks at %s, the nearest by %s (%.2f %% of the design "
              "questions go to the file of their kind with signatures of %d questions, %.2f %% with %d)" % (
                  desc, law, chosen["design"], SIGN, chosen["design-small"], SMALL))

    # the device: the answers the three readers gave in stage 210, the route chooses one of them
    with open(os.path.join(R, "stage175/data/gold.json")) as fh:
        gold = json.load(fh)
    with open(os.path.join(R, "stage188/data/gold.json")) as fh:
        gold.update(json.load(fh))
    said = {}
    for who in ("blind", "nq-all", "hotpot-all"):
        said[who] = {}
        for t in ("alone", "o1", "o2"):
            for a in rows(os.path.join(args.answers, "%s.%s.jsonl" % (who, t))):
                said[who][a["uuid"]] = a
    said["mixed"] = {}
    for t in ("alone", "o1", "o2"):
        for a in rows(os.path.join(args.mixed, "mixed.%s.jsonl" % t)):
            said["mixed"][a["uuid"]] = a

    def marks(who, keys):
        return np.array([scores_of(said[who][u]["answer"], gold[u]) for u in keys]).reshape(-1, 2)

    def split(a, b):
        only, lost = int((a * (1 - b)).sum()), int(((1 - a) * b).sum())
        return "both right %d, only the first %d, only the second %d (such a split by chance: %.3f)" % (
            int((a * b).sum()), only, lost, chance(only, lost))

    readers = [READER[k] for k in HOLD]
    conds = ("home",) + FIVE
    em, f1, went, got_all = {}, {}, {}, {}
    for cond in conds:
        idx = at(cond, args.part)
        keys = [str(u) for u in uuid[idx]]
        got = {w: marks(w, keys) for w in readers + ["mixed"]}
        pick = route(desc, law, SIGN, idx)
        got["route"] = np.stack([got[w] for w in readers])[pick, np.arange(len(keys))]
        got["known"] = got[READER.get(cond, "blind")]
        small = route(desc, law, SMALL, idx)
        got["route-256"] = np.stack([got[w] for w in readers])[small, np.arange(len(keys))]
        em[cond] = {w: pct(m[:, 0]) for w, m in got.items()}
        f1[cond] = {w: pct(m[:, 1]) for w, m in got.items()}
        went[cond] = [100 * float((pick == i).mean()) for i in range(len(HOLD))]
        got_all[cond] = got
    cols = readers + ["route", "known", "mixed"]
    print()
    print("  the %s parts, the exact match: every reader the device holds; route -- the answer of the reader whose "
          "signature is the nearest to the question; known -- the reader of the set when the set is known (blind "
          "where there is none); mixed -- the one reader of stage 199; then what part of the questions the route "
          "gives to every reader" % args.part)
    print("    %-22s %5s  %s    %s" % ("", "", "  ".join("%10s" % w for w in cols), "  ".join("%10s" % w for w in readers)))
    for cond in conds:
        print("    %-22s %5d  %s    %s" % (NAME[cond] + ":", len(got_all[cond]["route"]),
                                           "  ".join("%10.1f" % em[cond][w] for w in cols),
                                           "  ".join("%9.0f%%" % v for v in went[cond])))

    def middle(who, shorts, table=em):
        return float(np.mean([table[s][who] for s in shorts]))

    own, other = ("nq", "hotpot"), ("re", "drop", "bio")
    for label, shorts in (("the two sets with a skill", own), ("the three sets with no skill", other),
                          ("the five sets", FIVE)):
        print("    %-22s %5s  %s" % (label[:22] + ":", "", "  ".join("%10.1f" % middle(w, shorts) for w in cols)))
    print()
    if args.part == "dev":
        print("  the dev parts: no rule is read (the law was chosen on them)")
    else:
        loss = em["home"]["route"] - em["home"]["blind"]
        gap = middle("route", own) - middle("known", own)
        kept, found = loss > -PAYS, gap > -PAYS
        print("  R: %s (at home the device with the route answers %.1f %% against %.1f %% of blind alone, %+.1f: %s; "
              "on the two sets with a skill %.1f %% in the middle against %.1f %% of the readers of the sets, %+.1f: "
              "%s; the threshold is -%.1f in both)" % (
                  "the skills add up as files" if kept and found else
                  "the skills do not add up as files: " + ("the route does not find the skill and pays with the home"
                                                           if not kept and not found else
                                                           "the route pays with the home" if not kept else
                                                           "the route does not find the skill"),
                  em["home"]["route"], em["home"]["blind"], loss, "the home is kept" if kept else "the home pays",
                  middle("route", own), middle("known", own), gap,
                  "the route finds the skill" if found else "the route does not find the skill", PAYS))
        wide, house = middle("route", FIVE) - middle("mixed", FIVE), em["home"]["route"] - em["home"]["mixed"]
        print("  W: %s (the five sets: %.1f %% in the middle against %.1f %% of mixed, %+.1f; at home %.1f %% "
              "against %.1f %%, %+.1f; the threshold is -%.1f in both)" % (
                  "the device of files is not worse than the one school of several sets"
                  if wide > -BESIDE and house > -BESIDE else
                  "the device of files is worse than the one school of several sets: " + (
                      "on the five sets and at home" if wide <= -BESIDE and house <= -BESIDE else
                      "on the five sets" if wide <= -BESIDE else "at home"),
                  middle("route", FIVE), middle("mixed", FIVE), wide, em["home"]["route"], em["home"]["mixed"], house,
                  BESIDE))
        few_home = em["home"]["route-256"] - em["home"]["route"]
        few_own = middle("route-256", own) - middle("route", own)
        print("  S: %s (with signatures of %d questions the device answers %.1f %% at home and %.1f %% on the two "
              "sets with a skill against %.1f %% and %.1f %% with signatures of %d: %+.1f and %+.1f; the threshold is "
              "-%.1f in both)" % (
                  "hundreds of questions are enough for a signature" if few_home > -ENOUGH and few_own > -ENOUGH else
                  "a signature needs thousands of questions", SMALL, em["home"]["route-256"],
                  middle("route-256", own), em["home"]["route"], middle("route", own), SIGN, few_home, few_own, ENOUGH))

    # ten kinds: no reader stands behind most of them -- only where the question goes
    pools, asked = {}, {}
    for k in TEN:
        if k in HOLD:
            pools[k] = school[k]
            asked[k] = school[k][SIGN:SIGN + 1000] if args.part == "dev" else at(k, "test")
        else:
            pool = at(k, "dev", "spare")
            pools[k] = pool
            asked[k] = pool[SMALL:SMALL + 1000] if args.part == "dev" else at(k, "test" if k in FIVE else "last")
    each, mid = right_share(desc, law, SMALL, TEN, pools, asked)
    line = "ten kinds, a signature of %d questions each (%s): %s; in the middle %.1f %%" % (
        SMALL, "questions that are in no test part" if args.part == "dev" else "the test parts and the last %d "
        "questions of the four sets no reader has read" % LAST,
        ", ".join("%s %.1f %% of %d" % (NAME[k], v, len(asked[k])) for k, v in zip(TEN, each)), mid)
    if args.part == "dev":
        print("  for reading: " + line)
    else:
        print("  N: %s (%s; %.0f %% and more -- holds, %.0f %% and less -- does not hold)" % (
            "the route holds ten kinds" if mid >= TEN_HOLDS else
            "the route does not hold ten kinds" if mid <= TEN_FAILS else "the route holds ten kinds in part",
            line, TEN_HOLDS, TEN_FAILS))
    conf = np.zeros((len(TEN), len(TEN)))
    for i, k in enumerate(TEN):
        pick = route(desc, law, SMALL, asked[k], TEN, pools)
        conf[i] = 100 * np.bincount(pick, minlength=len(TEN)) / max(1, len(pick))
    print("  for reading: ten kinds, where the questions of a kind (a row) go, %:")
    print("    %-22s %s" % ("", " ".join("%8s" % k for k in TEN)))
    for i, k in enumerate(TEN):
        print("    %-22s %s" % (NAME[k] + ":", " ".join("%8.1f" % v for v in conf[i])))

    # for reading
    print()
    sizes = (16, 64, 256, 1024, SIGN)
    if args.part == "dev":
        print("  for reading: the size of the signature (the design questions, the share that goes to the own file "
              "-- %s; the middle): %s" % (", ".join(NAME[k] for k in HOLD), "; ".join(
                  "%d: %s; %.1f" % (n, ", ".join("%.1f" % v for v in right_share(desc, law, n)[0]),
                                    right_share(desc, law, n)[1]) for n in sizes)))
    else:
        tests = {k: at(k, "test") for k in HOLD}
        print("  for reading: the size of the signature (the test parts, the share that goes to the own file -- %s; "
              "the middle): %s" % (", ".join(NAME[k] for k in HOLD), "; ".join(
                  "%d: %s; %.1f" % (n, ", ".join("%.1f" % v for v in right_share(desc, law, n, asked=tests)[0]),
                                    right_share(desc, law, n, asked=tests)[1]) for n in sizes)))
    print("  for reading: the device with signatures of %d questions: at home %.1f %%, the two sets with a skill "
          "%.1f %%, the five sets %.1f %% (signatures of %d: %.1f, %.1f, %.1f)" % (
              SMALL, em["home"]["route-256"], middle("route-256", own), middle("route-256", FIVE), SIGN,
              em["home"]["route"], middle("route", own), middle("route", FIVE)))
    print("  for reading: the device with the route: at home %.1f %%, the five sets %.1f %% in the middle, it keeps "
          "%.2f of its home number (when the kind is known: %.1f, %.1f, %.2f; mixed: %.1f, %.1f, %.2f; blind alone: "
          "%.1f, %.1f, %.2f)" % tuple(v for w in ("route", "known", "mixed", "blind") for v in (
              em["home"][w], middle(w, FIVE), middle(w, FIVE) / em["home"][w])))
    print("  for reading: the three sets no reader has seen, the route against blind: %s; in the middle %.1f %% "
          "against %.1f %%" % (", ".join("%s %+.1f" % (NAME[s], em[s]["route"] - em[s]["blind"]) for s in other),
                               middle("route", other), middle("blind", other)))
    print("  for reading: F1 with the route: %s" % ", ".join(
        "%s %.1f (blind %.1f, mixed %.1f)" % (NAME[c], f1[c]["route"], f1[c]["blind"], f1[c]["mixed"]) for c in conds))
    print("  for reading: the pairs of answers, the route against blind at home: %s" % split(
        got_all["home"]["route"][:, 0], got_all["home"]["blind"][:, 0]))
    for s in own:
        print("  for reading: the pairs of answers, %s, the route against the reader of the set: %s" % (
            NAME[s], split(got_all[s]["route"][:, 0], got_all[s]["known"][:, 0])))
    every = {w: np.concatenate([got_all[c][w][:, 0] for c in conds]) for w in ("route", "mixed", "known")}
    print("  for reading: the pairs of answers, all the %d questions, the route against mixed: %s" % (
        len(every["route"]), split(every["route"], every["mixed"])))
    print("  for reading: the pairs of answers, all the questions, the route against the known kind: %s" % split(
        every["route"], every["known"]))
    if desc == "tokens":
        _, top, order, _ = law.split(":")
        full = [int((np.bincount(grams.take(int(top), int(order), school[k][:SIGN])[0], minlength=BUCKETS) > 0).sum())
                for k in HOLD]
        print("  the file of a signature: %d counters, %s of them are not empty (%s) -- %d KB as they are next to the "
              "1.37 MB of a reader; the school of a signature is one pass over the questions of the school, no step "
              "of a descent" % (BUCKETS, ", ".join(str(v) for v in full), ", ".join(NAME[k] for k in HOLD),
                                4 * BUCKETS // 1024))
    elif law == "near9":
        print("  the file of a signature: the descriptions of the %d questions of the school, %d numbers each (%.1f "
              "MB as float32) next to the 1.37 MB of a reader" % (SIGN, width[desc], 4e-6 * SIGN * width[desc]))
    else:
        n = width[desc] * (2 if law in ("scaled", "gauss") else 1)
        print("  the file of a signature: %d numbers (%d bytes as float32) next to the 1.37 MB of a reader; the school "
              "of a signature is one pass over the questions of the school, no step of a descent" % (n, 4 * n))

if __name__ == "__main__":
    main()
