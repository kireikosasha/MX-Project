"""Stage 227: the reference and the same 256 examples.

Stage 224: the device with no net takes a new kind of questions from the first 256 answers of its school -- a file
of a reader and two signatures -- and four such skills make it wider (the six sets of other people: 30.2 % against
25.9 % of words alone).  The reference of the line, GPT-2 small of stage 165 (124 million weights, all of them
taught on the questions of SQuAD), has read 40 GB before any school and answers the same six sets with no school of
them.  Here it gets the same examples: the first 256 questions of each of the four schools, 1024 pages, taught as it
was taught in stage 165 (the same aim, rate, batches; three epochs; the weights after the last epoch are kept --
there is nothing to choose an epoch by).  One model holds the four kinds: it has no files and no route.

    python equal227.py teach --model GPT2 --start gpt165.pt --school TEXT... --take 256 --save FILE
    python equal227.py decide --questions Q.npz --pages pages.npz --law law.json --part dev|test --few DIR
                              --all DIR --gold-news gold-3.json --before FILE... --after DIR [--cell DIR] [--trial]

--school  the school texts (more8-1, more8-2, more8-3 of stage 199, re8 of stage 218): the first --take pages of the
          taught part of each are the school (a page there is a paragraph, a question and its answer)
--few     the answers of the five files of stage 224 (words; words and the first 256 answers of a set)
--all     the answers of the five files of stage 218 (words; words and the whole school of a set)
--before  the answers the reference gave before this school (gpt176.*.jsonl of stages 176, 188 and of this stage)
--after   the folder with the answers it gives after it (gpt176.alone.jsonl, gpt176.o1.jsonl, ...)
--cell    the answers of stage 225 (the reader of stage 216 and its files of 256 examples), for reading
--trial   only the questions the reference has answered both before and after (a check of the glue, no rule)
"""
import argparse
import json
import math
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.environ.get("MX_RESULTS") or os.path.join(HERE, "..")
FEW = 256
MORE = 3.0          # Q: points over or under the reference
GPT_WEIGHTS, READER_WEIGHTS, CELL_WEIGHTS = 124439808, 340722, 889080


def teach(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    sys.path.insert(0, os.path.join(R, "stage162"))
    import tune162 as M  # (it puts stage 153 on the path)
    T = M.T
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model).to(device)
    model.load_state_dict(torch.load(args.start, map_location=device, weights_only=True))
    limit = model.config.n_positions
    texts, told = [], []
    for path in args.school:
        pages = T.pages([path])
        assert len(pages) >= args.take or args.small, "%s has %d pages" % (path, len(pages))
        texts += pages[:args.take]
        told.append("%s %d of %d pages" % (os.path.basename(path), len(pages[:args.take]), len(pages)))
    rows, cut = [], 0
    for t in texts:
        ids = [tok.bos_token_id] + tok.encode(t)
        cut += len(ids) > limit
        rows.append(ids[:limit])
    rows.sort(key=len)
    batches, i = [], 0
    while i < len(rows):
        j = i + 1
        while j < len(rows) and len(rows[j]) * (j + 1 - i) <= args.budget:
            j += 1
        batches.append(rows[i:j])
        i = j
    T.log("EQUAL227 teach on %s: %s goes to school on %s; %d pages, %d tokens (%d pages cut to %d tokens), %d "
          "batches an epoch, %d epochs, the step %g; the weights after the last epoch are kept" % (
              device, os.path.basename(args.start), "; ".join(told), len(rows), sum(map(len, rows)), cut, limit,
              len(batches), args.epochs, args.lr))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total, step = args.epochs * len(batches), 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = list(range(len(batches)))
        rng.shuffle(order)
        t0, loss_sum, tokens = time.time(), 0.0, 0
        for n, b in enumerate(order):
            batch = batches[b]
            width = max(map(len, batch))
            ids = torch.full((len(batch), width), tok.bos_token_id, dtype=torch.long)
            mask = torch.zeros((len(batch), width), dtype=torch.long)
            for k, r in enumerate(batch):
                ids[k, :len(r)] = torch.tensor(r)
                mask[k, :len(r)] = 1
            ids, mask = ids.to(device), mask.to(device)
            warm = max(1, total // 20)
            for group in opt.param_groups:
                group["lr"] = args.lr * (min(1.0, (step + 1) / warm) if step < warm
                                         else max(0.0, (total - step) / max(total - warm, 1)))
            logits = model(input_ids=ids, attention_mask=mask).logits[:, :-1]
            target, on = ids[:, 1:], mask[:, 1:].bool()
            loss = torch.nn.functional.cross_entropy(logits[on], target[on])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            loss_sum += loss.item() * int(on.sum())
            tokens += int(on.sum())
            if (n + 1) % 50 == 0:
                T.log("  epoch %d: %d of %d batches, a token costs %.3f bits (%.0f s)" % (
                    epoch, n + 1, len(batches), loss_sum / tokens / math.log(2), time.time() - t0))
        T.log("epoch %d taught (%.0f s): a token of the school costs %.3f bits" % (
            epoch, time.time() - t0, loss_sum / tokens / math.log(2)))
    model.eval()
    os.makedirs(os.path.dirname(os.path.abspath(args.save)), exist_ok=True)
    torch.save(model.state_dict(), args.save + ".new")
    os.replace(args.save + ".new", args.save)
    T.log("EQUAL227 teach done: %d pages, %d steps; a file of %d bytes: %s" % (
        len(rows), total, os.path.getsize(args.save), args.save))


def decide(args):
    import numpy as np
    sys.path.insert(0, os.path.join(R, "stage224"))
    import few224 as F  # (it puts stage 222 on the path, and that one stages 218, 217, 188)
    P = F.P
    V = P.V
    rows, scores_of = P.rows, P.scores_of
    KINDS, SETS, READER, NAME = P.KINDS, P.SETS, P.READER, P.NAME
    OWN, NONE, SIX = P.OWN, P.NONE, P.SIX
    TEXTS = ("alone", "o1", "o2", "o3")
    pc = lambda x: 100.0 * float(np.mean(x)) if len(x) else float("nan")  # noqa: E731

    def said_of(folder, names):
        said = {w: {} for w in names}
        for w in names:
            for t in TEXTS:
                for a in rows(os.path.join(folder, "%s.%s.jsonl" % (w, t))):
                    said[w][a["uuid"]] = a["answer"]
        return said

    big, few = P.Route(args.questions, args.pages), F.Few(args.questions, args.pages, FEW)
    weight, part = P.weight_of(args.law), args.part
    print("Stage 227: the reference and the same %d examples -- GPT-2 small of stage 165 (%d weights) taught further "
          "on the first %d questions of each of the four schools (one model, no files, no route), next to the "
          "device with no net and its files of %d examples under the route of stage 224 (five readers, %d weights)" % (
              FEW, GPT_WEIGHTS, FEW, FEW, 5 * READER_WEIGHTS))
    none = [READER[k] for k in KINDS]
    said = dict(nall=said_of(args.all, none), nfew=said_of(args.few, none))
    names = dict(nall=none, nfew=none)
    cfew = ["cell"] + ["%s-few" % k for k in KINDS[1:]]
    if args.cell and all(os.path.exists(os.path.join(args.cell, "%s.%s.jsonl" % (w, t))) for w in cfew for t in TEXTS):
        said["cfew"], names["cfew"] = said_of(args.cell, cfew), cfew
    before, after = {}, {}
    for path in args.before:
        for row in rows(path):
            before[row["uuid"]] = row["answer"]
    for t in TEXTS:
        path = os.path.join(args.after, "gpt176.%s.jsonl" % t)
        if os.path.exists(path):
            for row in rows(path):
                after[row["uuid"]] = row["answer"]
    idx = {c: few.at(c, part) for c in SETS}
    if args.trial:  # only the questions the reference has answered both before and after
        idx = {c: np.array([i for i in idx[c] if str(few.uuid[i]) in before and str(few.uuid[i]) in after],
                           dtype=np.int64) for c in SETS}
        print("  a trial: %s questions are answered by the reference before and after" % ", ".join(
            "%s %d" % (c, len(idx[c])) for c in SETS))
    with open(os.path.join(R, "stage175/data/gold.json")) as fh:
        gold = json.load(fh)
    with open(os.path.join(R, "stage188/data/gold.json")) as fh:
        gold.update(json.load(fh))
    with open(args.gold_news) as fh:
        gold.update(json.load(fh))

    def score(answers, c):
        return np.array([scores_of(answers[str(u)], gold[str(u)]) for u in few.uuid[idx[c]]]).reshape(-1, 2)

    marks = {f: {c: np.stack([score(said[f][w], c) for w in names[f]]) for c in SETS} for f in said}
    ref0 = {c: score(before, c) for c in SETS}
    ref1 = {c: score(after, c) for c in SETS}
    nobody = np.zeros(0, dtype=np.int64)  # a trial may leave a set with no question
    pick = {c: few.route(idx[c], weight) if len(idx[c]) else nobody for c in SETS}
    wide = {c: big.route(idx[c], weight) if len(idx[c]) else nobody for c in SETS}

    def got(f, c, route=None):  # the device: every question goes where the route sends it
        return marks[f][c][(route or pick)[c], np.arange(len(idx[c]))]

    def known(f, c):  # the file of the set when the set is known (the home file where the set has none)
        return marks[f][c][KINDS.index(c) if c in KINDS else 0]

    em = {}
    for c in SETS:
        em[c] = dict(words=pc(marks["nfew"][c][0][:, 0]), dev_few=pc(got("nfew", c)[:, 0]),
                     known_few=pc(known("nfew", c)[:, 0]), dev_all=pc(got("nall", c, wide)[:, 0]),
                     ref0=pc(ref0[c][:, 0]), ref1=pc(ref1[c][:, 0]), f1_dev=pc(got("nfew", c)[:, 1]),
                     f1_ref1=pc(ref1[c][:, 1]))
        if "cfew" in said:
            em[c]["cell"], em[c]["cell_few"] = pc(marks["cfew"][c][0][:, 0]), pc(got("cfew", c)[:, 0])
    mid = lambda who, shorts: float(np.mean([em[s][who] for s in shorts]))  # noqa: E731
    cols = ["words", "dev_few", "dev_all", "ref0", "ref1"] + (["cell", "cell_few"] if "cfew" in said else [])
    heads = ["words", "device-256", "device-all", "GPT before", "GPT+256"] + (
        ["cell", "cell-256"] if "cfew" in said else [])
    print()
    print("  the %s parts, the exact match.  The device with no net: words alone; the device with the files of %d "
          "examples (stage 224); with the files of the whole schools (stage 222).  The reference: before the "
          "school of the four kinds; after its %d pages%s" % (part, FEW, 4 * FEW, (
              ".  Over the cell of words (stage 225): the reader of stage 216 alone; the device with the files of "
              "%d examples" % FEW) if "cfew" in said else ""))
    print("    %-22s %5s  %s" % ("", "", "  ".join("%10s" % w for w in heads)))
    for c in SETS:
        print("    %-22s %5d  %s" % (NAME[c] + ":", len(idx[c]), "  ".join("%10.1f" % em[c][w] for w in cols)))
    for label, shorts in (("four sets with a school", OWN), ("two sets with none", NONE), ("the six sets", SIX)):
        print("    %-22s %5s  %s" % (label + ":", "", "  ".join("%10.1f" % mid(w, shorts) for w in cols)))
    print()
    if part == "dev" or args.trial:
        print("  %s: no rule is read" % ("a trial" if args.trial else "the dev parts"))
        return

    def split(x, y):
        only, lost = int((x * (1 - y)).sum()), int(((1 - x) * y).sum())
        return "both right %d, only the first %d, only the second %d (such a split by chance: %.3f)" % (
            int((x * y).sum()), only, lost, V.chance(only, lost))

    # Q: the same examples
    q = mid("dev_few", SIX) - mid("ref1", SIX)
    print("  Q: with the same %d examples of a kind the device answers %s the reference (the six sets in the "
          "middle: the device %.1f %% against %.1f %% of GPT-2 small, %+.1f; %d weights against %d; the pairs of "
          "answers on the six sets: %s; %.1f and more -- more often, -%.1f and less -- less often)" % (
              FEW, "more often than" if q >= MORE else "less often than" if q <= -MORE else "as often as",
              mid("dev_few", SIX), mid("ref1", SIX), q, 5 * READER_WEIGHTS, GPT_WEIGHTS, split(
                  np.concatenate([got("nfew", c)[:, 0] for c in SIX]),
                  np.concatenate([ref1[c][:, 0] for c in SIX])), MORE, MORE))
    print()
    print("  for reading, no rule:")
    g_dev, g_ref = mid("known_few", OWN) - mid("words", OWN), mid("ref1", OWN) - mid("ref0", OWN)
    print("    what the %d examples of a kind give on its set, the middle of the four: %+.1f to the reader of the "
          "device (its file, the kind known), %+.1f to the reference (%s)" % (FEW, g_dev, g_ref, ", ".join(
              "%s %+.1f and %+.1f" % (NAME[c], em[c]["known_few"] - em[c]["words"], em[c]["ref1"] - em[c]["ref0"])
              for c in OWN)))
    print("    the six sets before any school of them: words %.1f %%, the reference %.1f %% (%+.1f); after the "
          "%d examples a kind: %.1f %% and %.1f %% (%+.1f); the device with the whole schools: %.1f %%" % (
              mid("words", SIX), mid("ref0", SIX), mid("words", SIX) - mid("ref0", SIX), FEW, mid("dev_few", SIX),
              mid("ref1", SIX), q, mid("dev_all", SIX)))
    print("    the home: the device %.1f %% (words alone %.1f %%), the reference %.1f %% before and %.1f %% after "
          "the school of the four kinds (%+.1f: one model holds them all); the pairs at home, the device and the "
          "reference after: %s" % (
              em["home"]["dev_few"], em["home"]["words"], em["home"]["ref0"], em["home"]["ref1"],
              em["home"]["ref1"] - em["home"]["ref0"], split(got("nfew", "home")[:, 0], ref1["home"][:, 0])))
    print("    the two sets with no school (DROP and BioASQ): the device %.1f %% (words alone %.1f %%), the "
          "reference %.1f %% before and %.1f %% after" % (
              mid("dev_few", NONE), mid("words", NONE), mid("ref0", NONE), mid("ref1", NONE)))
    print("    F1, the six sets in the middle: the device %.1f %%, the reference after %.1f %%" % (
        mid("f1_dev", SIX), mid("f1_ref1", SIX)))
    if "cfew" in said:
        qc = mid("cell_few", SIX) - mid("ref1", SIX)
        print("    over the cell of words (stage 225; %d weights with the cell): the device with the files of %d "
              "examples answers %.1f %% on the six sets (%+.1f to the reference after) and %.1f %% at home (%+.1f)" % (
                  CELL_WEIGHTS + 5 * READER_WEIGHTS, FEW, mid("cell_few", SIX), qc, em["home"]["cell_few"],
                  em["home"]["cell_few"] - em["home"]["ref1"]))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    t = sub.add_parser("teach")
    t.add_argument("--model", required=True, help="the folder with the files of GPT-2")
    t.add_argument("--start", required=True, help="the kept weights of the reference (stage 165)")
    t.add_argument("--school", nargs="+", required=True)
    t.add_argument("--take", type=int, default=FEW, help="the first pages of every school")
    t.add_argument("--save", required=True)
    t.add_argument("--epochs", type=int, default=3)
    t.add_argument("--lr", type=float, default=5e-5)
    t.add_argument("--budget", type=int, default=2048, help="tokens in a batch of the teaching, padding counted")
    t.add_argument("--small", action="store_true", help="a trial: a school may hold fewer pages than --take")
    t.add_argument("--device", default="auto")
    t.add_argument("--seed", type=int, default=0)
    d = sub.add_parser("decide")
    d.add_argument("--questions", required=True)
    d.add_argument("--pages", required=True)
    d.add_argument("--law", required=True)
    d.add_argument("--part", choices=("dev", "test"), required=True)
    d.add_argument("--few", required=True)
    d.add_argument("--all", required=True)
    d.add_argument("--gold-news", required=True)
    d.add_argument("--before", nargs="+", required=True)
    d.add_argument("--after", required=True)
    d.add_argument("--cell")
    d.add_argument("--trial", action="store_true")
    args = ap.parse_args()
    teach(args) if args.what == "teach" else decide(args)


if __name__ == "__main__":
    main()
