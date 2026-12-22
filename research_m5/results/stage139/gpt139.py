"""Stage 139, a reference for reading: GPT-2 on the same questions.

A network with attention that reads from left to right (GPT-2, 124 million weights, taught on 40 GB of web pages with
Wikipedia taken out) gets the text of every question page of text139.py -- what stands between <text ...> and the
answer, with the XML entities of enwik8 turned back into their characters -- and what it gives to the answer is scored
next to the cells of score139.py:

  whole   the whole answer is likelier than not: the product of the probabilities of its tokens is above a half.
          The same measure as "the whole answer likelier than not" of the cells, however the answer is cut into pieces;
  each    every token of the answer gets more than a half.  A token is longer than a byte, so this is an easier test
          than "written" of the cells (every byte more than a half);
  greedy  every token of the answer is the likeliest one: a reader that always takes the likeliest token writes it.

A fact counts for a kind of page if its plain or its link form passes.  Nothing is taught.  The files of the model
are read from a folder (config.json, model.safetensors, tokenizer.json), the network is not asked for anything.

    python3 -I gpt139.py --model PATH/gpt2            (reads data/probes.jsonl and data/facts8)
"""
import argparse
import collections
import json
import math
import os
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
MB = 10 ** 6
REGION = dict(valid=(90 * MB, 91 * MB), test=(95 * MB, 100 * MB))
OPEN = b'<text xml:space="preserve">'
CONDS = ("closed", "sentence", "page")
KEYS = ("whole", "each", "greedy")
HALF = math.log(0.5)
T0 = time.time()


def log(s):
    print("%s (%.0f s)" % (s, time.time() - T0), flush=True)


def plain(b):
    """The text as it was before enwik8 wrote it into XML."""
    return b.decode("utf-8").replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", '"').replace("&amp;", "&")


def questions(split):
    """For every answer of the split: its record, the text before it and the answer, as GPT-2 gets them."""
    lo, hi = REGION[split]
    with open(os.path.join(HERE, "data", "facts8"), "rb") as fh:
        fh.seek(lo)
        text = fh.read(hi - lo)
    out = []
    with open(os.path.join(HERE, "data", "probes.jsonl")) as fh:
        for p in map(json.loads, fh):
            if p["split"] != split:
                continue
            at = p["at"]
            a = text.rfind(OPEN, 0, at)
            assert a >= 0 and text.find(b"</text>", a, at) < 0, "the answer is not in the text of a page"
            before, answer = plain(text[a + len(OPEN):at]), plain(text[at:at + p["length"]])
            assert answer == p["obj"], (answer, p["obj"])
            if before.endswith(" "):  # GPT-2 writes the space at the start of a word
                before, answer = before[:-1], " " + answer
            out.append((p, before, answer))
    return out


def read(model, tok, items, budget, limit):
    """For every item: the sum and the least of the log-probabilities of the tokens of the answer, whether every one
    of them is the likeliest token, and how many tokens the answer and the text before it take."""
    first = tok.bos_token_id
    rows = []
    for i, (_, before, answer) in enumerate(items):
        b, a = tok.encode(before), tok.encode(answer)
        assert a, "an empty answer"
        cut = max(0, len(b) - (limit - 1 - len(a)))
        rows.append((i, [first] + b[cut:], a, cut > 0))
    rows.sort(key=lambda r: len(r[1]) + len(r[2]))
    out = [None] * len(items)
    done, tokens = 0, 0
    while done < len(rows):
        batch = [rows[done]]
        longest = len(rows[done][1]) + len(rows[done][2])
        while done + len(batch) < len(rows):
            nxt = rows[done + len(batch)]
            longest = len(nxt[1]) + len(nxt[2])
            if longest * (len(batch) + 1) > budget:
                break
            batch.append(nxt)
        width = max(len(r[1]) + len(r[2]) for r in batch)
        ids = torch.full((len(batch), width), first, dtype=torch.long)
        mask = torch.zeros((len(batch), width), dtype=torch.long)
        for j, (_, b, a, _) in enumerate(batch):
            ids[j, :len(b) + len(a)] = torch.tensor(b + a)
            mask[j, :len(b) + len(a)] = 1
        with torch.no_grad():
            # the last layer for every place, the table of tokens only for the places of the answer: the table
            # for a whole batch (12000 places by 50257 tokens) would take 2.4 GB
            hidden = model.transformer(input_ids=ids, attention_mask=mask).last_hidden_state
            answers = [model.lm_head(hidden[j, len(b) - 1:len(b) + len(a) - 1]) for j, (_, b, a, _) in enumerate(batch)]
        for (i, b, a, was_cut), logits in zip(batch, answers):
            lp = torch.log_softmax(logits.double(), -1)
            got = lp[torch.arange(len(a)), torch.tensor(a)]
            out[i] = dict(sum=got.sum().item(), least=got.min().item(),
                          greedy=bool((lp.argmax(-1) == torch.tensor(a)).all()), tokens=len(a), before=len(b),
                          cut=was_cut)
        done += len(batch)
        tokens += int(mask.sum())
        if (done // 400) != ((done - len(batch)) // 400):
            log("  %d of %d pages read, %d tokens" % (done, len(rows), tokens))
    return out


def table(split, items, got, name):
    facts = collections.OrderedDict()
    for (p, _, _), g in zip(items, got):
        f = facts.setdefault(p["uuid"], dict(relation=p["relation"], in_passage=p["in_passage"],
                                             **{k: {} for k in KEYS}, form={}))
        passed = dict(whole=g["sum"] > HALF, each=g["least"] > HALF, greedy=g["greedy"])
        for k in KEYS:
            f[k][p["cond"]] = f[k].get(p["cond"], False) or passed[k]
            f["form"][k, p["cond"], p["form"]] = passed[k]
    facts = list(facts.values())

    def share(key, cond, only=None):
        pick = [f for f in facts if only is None or only(f)]
        return 100.0 * sum(f[key].get(cond, False) for f in pick) / len(pick) if pick else float("nan")

    inside = [f for f in facts if f["in_passage"]]
    print("%s: %d facts of %d relations; %s" % (split, len(facts), len({f["relation"] for f in facts}), name))
    print("  the answer takes %.2f tokens on average (%.2f in the link form); the text before it up to %d tokens; "
          "%d pages were cut at the start to fit" % (
              sum(g["tokens"] for (p, _, _), g in zip(items, got) if p["form"] == "plain") /
              max(1, sum(p["form"] == "plain" for p, _, _ in items)),
              sum(g["tokens"] for (p, _, _), g in zip(items, got) if p["form"] == "link") /
              max(1, sum(p["form"] == "link" for p, _, _ in items)),
              max(g["before"] for g in got), sum(g["cut"] for g in got)))
    print("  %-48s %7s %9s %7s %14s %14s" % ("", "closed", "sentence", "page", "page, answer", "page, answer"))
    print("  %-48s %7s %9s %7s %14s %14s" % ("", "", "", "", "in it", "not in it"))
    labels = dict(whole="the whole answer likelier than not", each="every token more than a half",
                  greedy="every token the likeliest (greedy)")
    for k in KEYS:
        print("  %-48s %6.1f%% %8.1f%% %6.1f%% %8.1f%% of %-4d %7.1f%% of %-4d" % (
            labels[k], share(k, "closed"), share(k, "sentence"), share(k, "page"),
            share(k, "page", lambda f: f["in_passage"]), len(inside),
            share(k, "page", lambda f: not f["in_passage"]), len(facts) - len(inside)))
    for c in ("closed", "page"):
        print("  %s by form, the whole answer likelier than not: %s" % (c, ", ".join(
            "%s %.1f %%" % (form, 100.0 * sum(f["form"].get(("whole", c, form), False) for f in facts) / len(facts))
            for form in ("plain", "link"))))
    # for reading next to the cells, whatever the answer is cut into: what the whole answer costs
    for c in CONDS:
        for form in ("plain", "link"):
            sums = sorted(g["sum"] for (p, _, _), g in zip(items, got) if p["cond"] == c and p["form"] == form)
            if sums:
                print("  %s, %s: the answer costs %.2f bits on average, the middle answer gets %.3f, "
                      "more than 0.1 gets %.1f %% of the answers" % (
                          c, form, -sum(sums) / len(sums) / math.log(2), math.exp(sums[len(sums) // 2]),
                          100.0 * sum(x > math.log(0.1) for x in sums) / len(sums)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="the folder with the files of GPT-2")
    ap.add_argument("--split", nargs="+", default=["test", "valid"])
    ap.add_argument("--budget", type=int, default=12000, help="tokens in a batch, padding counted")
    ap.add_argument("--first", type=int, default=0, help="a quick check: only the first N answers of a split")
    ap.add_argument("--show", type=int, default=0, help="print the first N answers one by one")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model)
    model.eval()
    limit = model.config.n_positions
    name = "%s, %d weights" % (os.path.basename(args.model.rstrip("/")), sum(p.numel() for p in model.parameters()))
    log("GPT139 %s, up to %d tokens" % (name, limit))
    for split in args.split:
        items = questions(split)
        if args.first:
            items = items[:args.first]
        got = read(model, tok, items, args.budget, limit)
        with open(os.path.join(HERE, "data", "gpt139-%s.%s.jsonl" % (os.path.basename(args.model.rstrip("/")), split)),
                  "w") as fh:
            for (p, _, _), g in zip(items, got):
                fh.write(json.dumps(dict(uuid=p["uuid"], cond=p["cond"], form=p["form"], **g)) + "\n")
        table(split, items, got, name)
        for (p, before, answer), g in list(zip(items, got))[:args.show]:
            print("   %s %-8s %-5s %r -> %r: whole %.3f, the least token %.3f, %s" % (
                p["relation"], p["cond"], p["form"], before[-60:], answer, math.exp(g["sum"]), math.exp(g["least"]),
                "greedy" if g["greedy"] else "-"))
        log("GPT139 %s done" % split)


if __name__ == "__main__":
    main()
