"""Stage 149, a reference that went to the same school: GPT-2 is taught on the taught part of the school of real
questions (the bytes 95..100 MB of school8 -- the pages the pointers are taught on, as the text GPT-2 would see: the
XML entities turned back into their characters), with the usual aim of a language model, every token of every page.
Before the school and after every epoch it reads the answers of the dev half exactly as gpt145.py does (gpt139.read,
unchanged); the epoch that reads the dev half cheapest is kept, and only with it the test half is read, once.

    python3 -I tune149.py --model PATH/gpt2 --data ../stage145/data --out data/gpt149-gpt2.jsonl
"""
import argparse
import copy
import json
import math
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.environ.get("MX_RESULTS", os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(R, "stage139"))
sys.path.insert(0, os.path.join(R, "stage145"))
import gpt139  # noqa: E402
import gpt145  # noqa: E402
from gpt139 import OPEN, log, plain  # noqa: E402

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

TAUGHT = (95 * 10 ** 6, 100 * 10 ** 6)
HALF = math.log(0.5)


def pages(data):
    """The texts of the pages of the taught part."""
    with open(os.path.join(data, "school8"), "rb") as fh:
        fh.seek(TAUGHT[0])
        text = fh.read(TAUGHT[1] - TAUGHT[0])
    out, at = [], 0
    while True:
        a = text.find(OPEN, at)
        if a < 0:
            break
        b = text.find(b"</text>", a)
        if b < 0:
            break
        out.append(plain(text[a + len(OPEN):b]))
        at = b
    return out


def summary(rows):
    sums = [g["sum"] for g in rows]
    return (-sum(sums) / len(sums) / math.log(2), 100.0 * sum(s > HALF for s in sums) / len(sums),
            100.0 * sum(g["greedy"] for g in rows) / len(rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="the folder with the files of GPT-2")
    ap.add_argument("--data", required=True, help="the data of stage 145: school8 and school-probes.jsonl")
    ap.add_argument("--out", required=True, help="where the lines of the answers go")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--budget", type=int, default=2048, help="tokens in a batch of the teaching, padding counted")
    ap.add_argument("--read-budget", type=int, default=12000)
    ap.add_argument("--pages", type=int, default=0, help="a quick check: only the first N pages are taught")
    ap.add_argument("--first", type=int, default=0, help="a quick check: only the first N answers of a half are read")
    ap.add_argument("--part", default="both", choices=("dev", "both"), help="dev: the test half is not read")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model)
    name = os.path.basename(args.model.rstrip("/"))
    limit = model.config.n_positions
    texts = pages(args.data)
    if args.pages:
        texts = texts[:args.pages]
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
    items = gpt145.questions(args.data)
    halves = {part: [it for it in items if it[0]["part"] == part] for part in ("dev", "test")}
    if args.first:
        halves = {part: its[:args.first] for part, its in halves.items()}
    log("TUNE149 %s, %d weights: %d pages of the taught part, %d tokens (%d pages cut to %d tokens), %d batches an "
        "epoch; %d answers of the dev half, %d of the test half" % (
            name, sum(p.numel() for p in model.parameters()), len(rows), sum(map(len, rows)), cut, limit, len(batches),
            len(halves["dev"]), len(halves["test"])))
    model.eval()
    before = gpt139.read(model, tok, halves["dev"], args.read_budget, limit)
    log("before the school, the dev half: the answer costs %.2f bits, the whole answer more than a half %.1f %%, every "
        "token the likeliest %.1f %%" % summary(before))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total, step, best = args.epochs * len(batches), 0, None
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
            warm = max(1, total // 20)
            for group in opt.param_groups:
                group["lr"] = args.lr * (min(1.0, (step + 1) / warm) if step < warm else max(0.0, (total - step) / (total - warm)))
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
            if (n + 1) % 100 == 0:
                log("  epoch %d: %d of %d batches, a token costs %.3f bits (%.0f s)" % (
                    epoch, n + 1, len(batches), loss_sum / tokens / math.log(2), time.time() - t0))
        model.eval()
        got = gpt139.read(model, tok, halves["dev"], args.read_budget, limit)
        bits, whole, greedy = summary(got)
        log("epoch %d taught (%.0f s): a token of the school costs %.3f bits; the dev half: the answer costs %.2f bits, "
            "the whole answer more than a half %.1f %%, every token the likeliest %.1f %%" % (
                epoch, time.time() - t0, loss_sum / tokens / math.log(2), bits, whole, greedy))
        if best is None or bits < best[0]:
            best = (bits, epoch, copy.deepcopy(model.state_dict()), got)
    model.load_state_dict(best[2])
    model.eval()
    log("kept epoch %d of %d (the dev half: the answer costs %.2f bits)" % (best[1], args.epochs, best[0]))
    out = {"dev": best[3]}
    if args.part == "both":
        out["test"] = gpt139.read(model, tok, halves["test"], args.read_budget, limit)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        for part, got in out.items():
            for (p, _, _), g in zip(halves[part], got):
                fh.write(json.dumps(dict(uuid=p["uuid"], part=p["part"], nth=p["nth"], **g)) + "\n")
    for part, got in out.items():
        print("%s half, %d answers: the answer costs %.2f bits, the whole answer more than a half %.1f %%, every token "
              "the likeliest %.1f %%" % ((part, len(got)) + summary(got)))
    log("TUNE149 %s done" % name)


if __name__ == "__main__":
    main()
