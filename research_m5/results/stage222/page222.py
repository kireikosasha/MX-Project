"""Stage 222: the route sees the page.

Stages 218 and 219: the device with no net holds five files of a reader (words and words taught further on one set
of questions each); a route gives every question to one file.  The route of stage 217 looks at the question only: a
file carries a signature -- the counts of the hashed runs of tokens of the first 3000 questions of its school -- and
a question goes to the file under whose counts it is the most likely.  A third of the home questions went to other
files.  But the device never answers a question without a page.  Here a file carries one more signature, counted the
same way from the pages that stand over those school questions, and the page under a question is scored by it:

    score of a file = the sum over the runs of the question + what the page counts for

where the page counts for WEIGHT times the mean over its runs (a page is twenty times longer than a question), or for
the whole sum over its runs (WEIGHT all).  Nothing is taught; no answer is read to choose the weight.

    python page222.py describe --questions Q.npz --squad DIR --train DIR --mrqa DIR --out pages.npz [--plain]
    python page222.py design   --questions Q.npz --pages pages.npz --out law.json
    python page222.py decide   --questions Q.npz --pages pages.npz --law law.json --pages-plain plain.npz
                               --law-plain law-plain.json --part dev|test --answers DIR --rehearsal DIR
                               --gold-news gold-3.json

describe  the page of every question of stage 218 (questions.npz of route218.py), as the texts of the device hold it
          (text145.line), in tokens of route218.tokens
design    the dev parts and the questions of the schools after the first 3000: what share goes to the file of its
          kind under every weight; the weight with the largest middle of the five kinds is written to law.json
          (--plain of describe: the marks the files of the sets put into a page -- [PAR], [TLE], [SEP], <P>, ... --
          are taken away first; the design is made for such pages apart)
decide    the answers the five files gave in stage 218 (and the files with the rehearsal of stage 219), with the
          route of stage 218 and with the route that sees the page; test: the rules of README
"""
import argparse
import gzip
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.environ.get("MX_RESULTS") or os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(R, "stage218"))
sys.path.insert(0, os.path.join(R, "stage217"))
sys.path.insert(0, os.path.join(R, "stage145"))
import route218 as V  # noqa: E402  (it imports route217, which puts stages 188 and 208 on the path)
from decide188 import pct, rows, scores_of  # noqa: E402
from text145 import line  # noqa: E402

W = V.W
KINDS, SETS, READER, NAME, SIGN = V.KINDS, V.SETS, V.READER, V.NAME, V.SIGN
OWN, NONE, SIX = V.OWN, V.NONE, V.SIX
WEIGHTS = (0.0, 5.0, 10.0, 20.0, 40.0, 80.0, "all")  # 0: the route of stage 218
HELPS, HELPS_NOT = 5.0, 1.0   # P: points of the share that goes to the own file, the middle of the five kinds
PAYS, HARMS = V.PAYS, V.HARMS  # R: 2.0, U: 1.5 -- as in stages 218 and 219
CHEAP, DEAR, ENOUGH = V.CHEAP, V.DEAR, V.ENOUGH
TEXT, MARKS = 2 / 3, 1 / 3    # M: the part of the gain of P that the page keeps with its marks taken away
# the marks the files of MRQA put into a page: [PAR] [TLE] [SEP] of HotpotQA, <P> </P> <Table> ... of NaturalQuestions
MARK = re.compile(r"\[(?:PAR|TLE|SEP|DOC|TAB)\]|</?[A-Za-z][A-Za-z0-9]*\s*/?>")


def squad_pages(path):
    with open(path) as fh:
        data = json.load(fh)["data"]
    return {qa["id"]: par["context"] for page in data for par in page["paragraphs"] for qa in par["qas"]}


def mrqa_pages(path, wanted):
    """qid -> the context of a file of MRQA, only the wanted ones; the reading stops when all of them are found."""
    left, out = set(wanted), {}
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for row in map(json.loads, fh):
            for qa in row.get("qas", ()):
                if qa["qid"] in left:
                    left.discard(qa["qid"])
                    out[qa["qid"]] = row["context"]
            if not left:
                break
    assert not left, (path, len(left))
    return out


def describe(args):
    z = np.load(args.questions)
    kind, role, uuid = z["kind"], z["role"], z["uuid"]
    text = {}

    def ids(k, *roles):
        return [str(u) for u in uuid[(kind == k) & np.isin(role, roles)]]

    train, dev = squad_pages(os.path.join(args.squad, "train-v1.1.json")), squad_pages(
        os.path.join(args.squad, "dev-v1.1.json"))
    text.update((u, train[u]) for u in ids("home", "school"))
    text.update((u, dev[u]) for u in ids("home", "dev", "test"))
    for k in ("nq", "hotpot", "news"):
        text.update(mrqa_pages(os.path.join(args.train, V.FILES[k] + ".jsonl.gz"), ids(k, "school")))
    text.update(mrqa_pages(os.path.join(args.mrqa, "RelationExtraction.jsonl.gz"), ids("re", "school")))
    for k in SIX:
        text.update(mrqa_pages(os.path.join(args.mrqa, NAME[k] + ".jsonl.gz"), ids(k, "dev", "test")))
    assert len(text) == len(uuid) == len(set(uuid.tolist())), (len(text), len(uuid))
    number, pages, page = {}, [], np.zeros(len(uuid), dtype=np.int64)
    marked = {}
    for i, u in enumerate(uuid):
        if MARK.search(text[str(u)]):
            marked[str(kind[i])] = marked.get(str(kind[i]), 0) + 1
        t = line(MARK.sub(" ", text[str(u)]) if args.plain else text[str(u)])
        if t not in number:
            number[t] = len(pages)
            pages.append(t)
        page[i] = number[t]
    tok, rank, looks, tok_at = V.tokens(pages, args.counts)
    np.savez_compressed(args.out, uuid=uuid, page=page, tok=tok, rank=rank, look=looks, tok_at=tok_at)
    print("PAGE222 describe%s: %d questions stand under %d different pages, %d tokens (%.0f a page); kept in %s" % (
        " (the marks of the sets are taken away)" if args.plain else "", len(uuid), len(pages), len(tok),
        len(tok) / len(pages), args.out))
    print("  the questions whose page carries a mark of its set: %s" % (", ".join(
        "%s %d of %d" % (NAME[k], marked.get(k, 0), int((kind == k).sum())) for k in SETS)))
    for k in SETS:
        got = []
        for r in ("school", "dev", "test"):
            ix = np.flatnonzero((kind == k) & (role == r))
            if len(ix):
                own = np.unique(page[ix])
                got.append("%s %d questions under %d pages of %.0f tokens" % (
                    r, len(ix), len(own), float(np.mean(np.diff(tok_at)[own]))))
        print("  %-22s %s" % (NAME[k] + ":", "; ".join(got)))


class Route:
    """The two signatures of every file and the score of a question with its page."""

    def __init__(self, questions, pages):
        z, zp = np.load(questions), np.load(pages)
        self.kind, self.role, self.uuid, self.page = z["kind"], z["role"], z["uuid"], zp["page"]
        assert np.array_equal(zp["uuid"], self.uuid)
        self.gq, self.gp = W.Grams(z), W.Grams(zp)
        with open(os.path.join(R, "stage217/law.json")) as fh:
            chosen = json.load(fh)
        assert chosen["desc"] == "tokens" and chosen["sign"] == SIGN, chosen
        self.law = chosen["law"]
        _, top, order, alpha = self.law.split(":")
        self.top, self.order, self.alpha = int(top), int(order), float(alpha)
        self.school = {k: self.at(k, "school") for k in KINDS}
        asked = set(self.page[np.isin(self.role, ("dev", "test"))].tolist())
        self.sign_q = [self.school[k][:SIGN] for k in KINDS]
        self.sign_p, self.left = [], {}
        for k in KINDS:  # a page that stands under a question of the dev or test parts is not counted
            own = np.unique(self.page[self.school[k][:SIGN]])
            keep = np.array([p for p in own.tolist() if p not in asked], dtype=np.int64)
            self.sign_p.append(keep)
            self.left[k] = (len(keep), len(own) - len(keep))
        self.logq = self.counts(self.gq, self.sign_q)
        self.logp = self.counts(self.gp, self.sign_p)

    def at(self, k, *roles):
        return np.flatnonzero((self.kind == k) & np.isin(self.role, roles))

    def counts(self, grams, signs):
        out = []
        for idx in signs:
            c = np.bincount(grams.take(self.top, self.order, idx)[0], minlength=W.BUCKETS).astype(np.float64)
            out.append(np.log((c + self.alpha) / (c.sum() + self.alpha * W.BUCKETS)))
        return out

    def sums(self, grams, logs, asked):
        f, o = grams.take(self.top, self.order, asked)
        s = np.stack([np.bincount(o, weights=lp[f], minlength=len(asked)) for lp in logs], 1).reshape(len(asked), -1)
        return s.astype(np.float64), np.bincount(o, minlength=len(asked)).astype(np.float64)

    def route(self, ix, weight):
        """The file of every question of ix: 0 is the home file."""
        sq, _ = self.sums(self.gq, self.logq, ix)
        if weight == 0.0:
            return sq.argmax(1)
        sp, n = self.sums(self.gp, self.logp, self.page[ix])
        if weight == "all":
            return (sq + sp).argmax(1)
        return (sq + float(weight) * sp / np.maximum(n, 1.0)[:, None]).argmax(1)


def head(r):
    print("  the law of the counts is the law of stage 217 (%s), for the question and for the page; a signature is "
          "counted from the first %d questions of a school and from the pages over them (%s; a page that stands "
          "under a question of the dev or test parts is left out: %s)" % (
              r.law, SIGN, ", ".join("%s %d pages" % (k, r.left[k][0]) for k in KINDS),
              ", ".join("%s %d" % (k, r.left[k][1]) for k in KINDS)))


def name_of(w):
    return "all" if w == "all" else "%g" % w


def design(args):
    r = Route(args.questions, args.pages)
    print("Stage 222, the design: where the questions go when the route sees the page (no answer is read)")
    head(r)
    held = {k: np.concatenate([r.at(k, "dev"), r.school[k][SIGN:]]) for k in KINDS}
    print("  the questions held out of the signatures -- the dev parts and the schools after the first %d: %s" % (
        SIGN, ", ".join("%s %d" % (k, len(held[k])) for k in KINDS)))
    print("  the share that goes to the file of its kind; the weight of the page 0 is the route of stage 218")
    print("    %-8s %s %8s" % ("weight", "  ".join("%8s" % k for k in KINDS), "middle"))
    table = []
    for w in WEIGHTS:
        each = [100.0 * float((r.route(held[k], w) == i).mean()) for i, k in enumerate(KINDS)]
        table.append((name_of(w), each, float(np.mean(each))))
        print("    %-8s %s %8.2f" % (name_of(w), "  ".join("%8.1f" % v for v in each), table[-1][2]))
    best = max(range(len(table)), key=lambda i: (round(table[i][2], 9), -i))
    with open(args.out, "w") as fh:
        json.dump({"weight": table[best][0], "table": table, "law": r.law, "sign": SIGN}, fh)
    print("  chosen: the weight %s (the middle %.2f; the route of stage 218 %.2f) -- written to %s" % (
        table[best][0], table[best][2], table[0][2], os.path.basename(args.out)))
    print("  the dev parts of the two sets with no file (the share that stays with the home file), by the weight: %s"
          % "; ".join("%s: %s" % (name_of(w), ", ".join("%s %.0f %%" % (
              NAME[c], 100.0 * float((r.route(r.at(c, "dev"), w) == 0).mean())) for c in NONE)) for w in WEIGHTS))


def weight_of(path):
    with open(path) as fh:
        law = json.load(fh)
    return "all" if law["weight"] == "all" else float(law["weight"])


def decide(args):
    r, bare = Route(args.questions, args.pages), Route(args.questions, args.pages_plain)
    weight, weight_bare = weight_of(args.law), weight_of(args.law_plain)
    part = args.part
    print("Stage 222: the route sees the page -- the five files of stage 218 (words and words taught further on one "
          "set each) with the route of stage 218 (the question only) and with the route that scores the page too "
          "(the weight of the page %s, chosen with no answer read)" % name_of(weight))
    head(r)
    idx = {c: r.at(c, part) for c in SETS}
    old = {c: r.route(idx[c], 0.0) for c in SETS}
    new = {c: r.route(idx[c], weight) for c in SETS}
    txt = {c: bare.route(idx[c], weight_bare) for c in SETS}  # the page with the marks of its set taken away
    was = W.Grams.route(r.gq, r.law, r.sign_q, np.concatenate([idx[c] for c in SETS]))
    assert np.array_equal(was, np.concatenate([old[c] for c in SETS])), "the route of stage 218 is not repeated"
    with open(os.path.join(R, "stage175/data/gold.json")) as fh:
        gold = json.load(fh)
    with open(os.path.join(R, "stage188/data/gold.json")) as fh:
        gold.update(json.load(fh))
    with open(args.gold_news) as fh:
        gold.update(json.load(fh))
    readers = [READER[k] for k in KINDS]

    def marks_of(folders):
        said = {w: {} for w in readers}
        for w, folder in zip(readers, folders):
            for t in ("alone", "o1", "o2", "o3"):
                for a in rows(os.path.join(folder, "%s.%s.jsonl" % (w, t))):
                    said[w][a["uuid"]] = a["answer"]
        return {c: np.stack([np.array([scores_of(said[w][str(u)], gold[str(u)]) for u in r.uuid[idx[c]]]).reshape(
            -1, 2) for w in readers]) for c in SETS}

    plain = marks_of([args.answers] * 5)
    again = marks_of([args.answers] + [args.rehearsal] * 4)  # the home file is words in both

    def got(marks, c, pick):
        """[questions, 2]: the exact match and F1 of the answer of the file pick gives every question of c."""
        return marks[c][pick, np.arange(len(pick))]

    def known(marks, c):
        return marks[c][KINDS.index(c) if c in KINDS else 0]

    em = {}
    for c in SETS:
        em[c] = dict(words=pct(plain[c][0][:, 0]), known=pct(known(plain, c)[:, 0]),
                     old=pct(got(plain, c, old[c])[:, 0]), new=pct(got(plain, c, new[c])[:, 0]),
                     known2=pct(known(again, c)[:, 0]), old2=pct(got(again, c, old[c])[:, 0]),
                     new2=pct(got(again, c, new[c])[:, 0]), any=pct(plain[c].max(0)[:, 0]),
                     txt=pct(got(plain, c, txt[c])[:, 0]), txt2=pct(got(again, c, txt[c])[:, 0]))
    mid = lambda who, shorts: float(np.mean([em[s][who] for s in shorts]))  # noqa: E731
    cols = ("words", "known", "old", "new", "txt", "old2", "new2", "txt2")
    print()
    print("  the %s parts, the exact match: words alone; known -- the file of the set when the set is known; the "
          "device with the route of stage 218; the device with the route that sees the page; the device with the "
          "route that sees the page without the marks of its set (text); the same three with the files of stage 219 "
          "(taught with the rehearsal of the home); then the share of the questions that goes to the file of the "
          "set (to the home file where the set has none): was -> with the page -> with the page without marks"
          % part)
    print("    %-22s %5s  %s    %s" % ("", "", "  ".join("%9s" % w for w in (
        "words", "known", "route", "page", "text", "reh-route", "reh-page", "reh-text")), "own file"))
    share = {}
    for c in SETS:
        own = KINDS.index(c) if c in KINDS else 0
        share[c] = tuple(100.0 * float((p[c] == own).mean()) for p in (old, new, txt))
        print("    %-22s %5d  %s    %5.1f%% -> %5.1f%% -> %5.1f%%" % (NAME[c] + ":", len(idx[c]), "  ".join(
            "%9.1f" % em[c][w] for w in cols), share[c][0], share[c][1], share[c][2]))
    for label, shorts in (("four sets with a file", OWN), ("two sets with no file", NONE), ("the six sets", SIX)):
        print("    %-22s %5s  %s" % (label + ":", "", "  ".join("%9.1f" % mid(w, shorts) for w in cols)))
    print()
    print("  where the questions of a set go with the page, %:")
    print("    %-22s %s" % ("", "  ".join("%7s" % k for k in KINDS)))
    for c in SETS:
        print("    %-22s %s" % (NAME[c] + ":", "  ".join(
            "%7.1f" % (100.0 * float((new[c] == i).mean())) for i in range(len(KINDS)))))
    print()
    if part == "dev":
        print("  the dev parts: no rule is read")
        return
    five = float(np.mean([share[k][1] for k in KINDS])) - float(np.mean([share[k][0] for k in KINDS]))
    print("  P: the page %s the route (the share of the questions that goes to the file of its kind, the middle of "
          "the five kinds: %.1f %% with the page against %.1f %% with the question only, %+.1f; %s; %.1f and more -- "
          "helps, %.1f and less -- does not)" % (
              "helps" if five >= HELPS else "does not help" if five <= HELPS_NOT else "helps a little",
              float(np.mean([share[k][1] for k in KINDS])), float(np.mean([share[k][0] for k in KINDS])), five,
              ", ".join("%s %.1f -> %.1f" % (NAME[k], share[k][0], share[k][1]) for k in KINDS), HELPS, HELPS_NOT))
    three = float(np.mean([share[k][2] for k in KINDS])) - float(np.mean([share[k][0] for k in KINDS]))
    part_kept = three / five if five > 0 else float("nan")
    print("  M: %s (with the marks of the sets taken away from the pages the share that goes to the own file is "
          "%.1f %% in the middle of the five kinds, %+.1f to the question only -- %.2f of the gain of the page as it "
          "is; %s; %.2f and more -- the text, %.2f and less -- the marks; the weight of the page there is %s)" % (
              "nothing to split: the page does not help" if five < HELPS
              else "the text of the page carries its kind" if part_kept >= TEXT
              else "the marks of the sets carry the kind of the page" if part_kept <= MARKS
              else "the text and the marks carry the kind of the page together",
              float(np.mean([share[k][2] for k in KINDS])), three, part_kept,
              ", ".join("%s %.1f" % (NAME[k], share[k][2]) for k in KINDS), TEXT, MARKS, name_of(weight_bare)))
    home, skill = em["home"]["new"] - em["home"]["words"], mid("new", OWN) - mid("known", OWN)
    kept, found = home > -PAYS, skill > -PAYS
    print("  R: with the route that sees the page five skills %s (at home the device answers %.1f %% against %.1f %% "
          "of words alone, %+.1f: the home %s; on the four sets with a file %.1f %% in the middle against %.1f %% of "
          "the files of the sets, %+.1f: the skill %s; the threshold is -%.1f in both; with the route of stage 218: "
          "%+.1f and %+.1f)" % (
              "add up as files" if kept and found else "do not add up as files: %s" % (
                  "the home pays and the skill is not found" if not kept and not found
                  else "the home pays" if not kept else "the skill is not found"),
              em["home"]["new"], em["home"]["words"], home, "is kept" if kept else "pays",
              mid("new", OWN), mid("known", OWN), skill, "is found" if found else "is not found", PAYS,
              em["home"]["old"] - em["home"]["words"], mid("old", OWN) - mid("known", OWN)))
    none = mid("new", NONE) - mid("words", NONE)
    print("  U: with the route that sees the page the files %s the kinds with no file (DROP and BioASQ: the device "
          "answers %.1f %% in the middle against %.1f %% of words alone, %+.1f; with the route of stage 218 %.1f %%, "
          "%+.1f; the threshold is -%.1f)" % (
              "do not harm" if none > -HARMS else "harm", mid("new", NONE), mid("words", NONE), none,
              mid("old", NONE), mid("old", NONE) - mid("words", NONE), HARMS))

    def cost(pick):
        own, went, n = [], [], 0
        for i, k in enumerate(KINDS):
            off = pick[k] != i
            own.append(plain[k][i][off, 0])
            went.append(got(plain, k, pick[k])[off, 0])
            n += int(off.sum())
        own, went = np.concatenate(own), np.concatenate(went)
        return n, pct(own), pct(went)

    n1, a1, b1 = cost(new)
    n0, a0, b0 = cost(old)
    print("  C: %s (the questions of the five kinds with a file that the route with the page gave to another file: "
          "%d; their own file answers %.1f %% of them, the file they went to %.1f %%: %.1f points; with the route of "
          "stage 218: %d questions, %.1f %% and %.1f %%, %.1f points; %.1f and less -- cheap, %.1f and more -- dear; "
          "at least %d questions)" % (
              "too few wrong turns to say" if n1 < ENOUGH else "a wrong turn of the route is cheap" if a1 - b1 <= CHEAP
              else "a wrong turn of the route is dear" if a1 - b1 >= DEAR else "a wrong turn of the route costs a part",
              n1, a1, b1, a1 - b1, n0, a0, b0, a0 - b0, CHEAP, DEAR, ENOUGH))
    print()
    keeps = lambda who: mid(who, SIX) / em["home"][who]  # noqa: E731
    print("  for reading: the device with the page: at home %.1f %%, the six sets %.1f %% in the middle, it keeps "
          "%.2f of its home number (the route of stage 218: %.1f, %.1f, %.2f; when the kind is known: %.1f, %.1f, "
          "%.2f; words alone: %.1f, %.1f, %.2f; were the best of the five files taken for every question: %.1f, "
          "%.1f)" % (em["home"]["new"], mid("new", SIX), keeps("new"), em["home"]["old"], mid("old", SIX),
                     keeps("old"), em["home"]["known"], mid("known", SIX), keeps("known"), em["home"]["words"],
                     mid("words", SIX), keeps("words"), em["home"]["any"], mid("any", SIX)))
    print("  for reading: the files with the rehearsal of stage 219 under the route with the page: at home %.1f %% "
          "(%+.1f to words alone), the four sets with a file %.1f %% (%+.1f to the plain files of the sets), the two "
          "sets with no file %.1f %% (%+.1f), the six sets %.1f %%; under the route of stage 218 they gave %.1f, "
          "%.1f, %.1f, %.1f" % (
              em["home"]["new2"], em["home"]["new2"] - em["home"]["words"], mid("new2", OWN),
              mid("new2", OWN) - mid("known", OWN), mid("new2", NONE), mid("new2", NONE) - mid("words", NONE),
              mid("new2", SIX), em["home"]["old2"], mid("old2", OWN), mid("old2", NONE), mid("old2", SIX)))
    print("  for reading: the device with the page without the marks of the sets: at home %.1f %% (%+.1f to words "
          "alone), the four sets with a file %.1f %% (%+.1f to the files of the sets), the two sets with no file "
          "%.1f %% (%+.1f), the six sets %.1f %%; with the files of stage 219: %.1f, %.1f, %.1f, %.1f" % (
              em["home"]["txt"], em["home"]["txt"] - em["home"]["words"], mid("txt", OWN),
              mid("txt", OWN) - mid("known", OWN), mid("txt", NONE), mid("txt", NONE) - mid("words", NONE),
              mid("txt", SIX), em["home"]["txt2"], mid("txt2", OWN), mid("txt2", NONE), mid("txt2", SIX)))
    five188 = [s for s in SIX if s != "news"]
    print("  for reading: the five sets of stage 188 in the middle: the device with the page %.1f %%, with the route "
          "of stage 218 %.1f %%, with the page without marks %.1f %%, when the kind is known %.1f %%, words alone "
          "%.1f %%" % (mid("new", five188), mid("old", five188), mid("txt", five188), mid("known", five188),
                       mid("words", five188)))

    def split(a, b):
        only, lost = int((a * (1 - b)).sum()), int(((1 - a) * b).sum())
        return "both right %d, only the first %d, only the second %d (such a split by chance: %.3f)" % (
            int((a * b).sum()), only, lost, V.chance(only, lost))

    cat = lambda marks, pick: np.concatenate([got(marks, c, pick[c])[:, 0] for c in SETS])  # noqa: E731
    print("  for reading: the pairs of answers, all the %d questions, the route with the page against the route of "
          "stage 218: %s" % (sum(len(idx[c]) for c in SETS), split(cat(plain, new), cat(plain, old))))
    print("  for reading: the pairs of answers, at home, the route with the page against words alone: %s" % split(
        got(plain, "home", new["home"])[:, 0], plain["home"][0][:, 0]))
    print("  for reading: the pairs of answers, all the questions, the route with the page against the known kind: %s"
          % split(cat(plain, new), np.concatenate([known(plain, c)[:, 0] for c in SETS])))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("describe")
    d.add_argument("--questions", required=True)
    d.add_argument("--squad", required=True)
    d.add_argument("--train", required=True, help="the folder with the training sets of MRQA")
    d.add_argument("--mrqa", required=True, help="the folder with the development sets of MRQA")
    d.add_argument("--counts", default=os.path.join(R, "stage146/data/word-counts.npz"))
    d.add_argument("--out", required=True)
    d.add_argument("--plain", action="store_true", help="the marks of the sets are taken away from the pages")
    g = sub.add_parser("design")
    g.add_argument("--questions", required=True)
    g.add_argument("--pages", required=True)
    g.add_argument("--out", required=True)
    c = sub.add_parser("decide")
    c.add_argument("--questions", required=True)
    c.add_argument("--pages", required=True)
    c.add_argument("--law", required=True)
    c.add_argument("--pages-plain", required=True)
    c.add_argument("--law-plain", required=True)
    c.add_argument("--part", required=True, choices=("dev", "test"))
    c.add_argument("--answers", required=True, help="the answers of the five files of stage 218")
    c.add_argument("--rehearsal", required=True, help="the answers of the four files of stage 219")
    c.add_argument("--gold-news", required=True)
    args = ap.parse_args()
    {"describe": describe, "design": design, "decide": decide}[args.cmd](args)


if __name__ == "__main__":
    main()
