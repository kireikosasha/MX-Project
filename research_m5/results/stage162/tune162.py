"""Stage 162: the reference reads what the device reads.  GPT-2 small is taught as in stage 149 (tune153.py with one
school text is tune149.py: the usual aim of a language model, every token of every page of the taught part of the
school of stage 145; the same rate, the same batches, the epoch that reads the dev half cheapest is kept).  Its
weights are kept, and it reads the answers of any text laid out as the school is -- the question alone on its page,
the page a search found, the page that was edited -- by the reading of stage 149 (the text of the page before the
answer, then the answer).

    python tune162.py --model gpt2 --school school8 --probes school-probes.jsonl --save gpt162.pt --out DIR \\
        --read school school8 school-probes.jsonl valid any \\
        --read alone alone8 alone-probes.jsonl taught any \\
        --read find find8 find-probes.jsonl taught all,valid

--read NAME TEXT PROBES WHERE CONDS: WHERE is valid (the megabyte 90..91 of the text; the answers with split valid)
or taught (its bytes 95..100 MB); CONDS is any or the ways (cond) to read, with commas.  The lines go to
DIR/gpt162.NAME.jsonl.  With --save, when the file is there, nothing is taught: the kept weights read.
"""
import argparse
import json
import math
import os
import random
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage153"))
import tune153 as T  # noqa: E402

PLACES = {"valid": T.VALID, "taught": T.TAUGHT}


def items_of(path, probes, where, conds):
    """For every answer: its record, the text of the page before the answer and the answer, as GPT-2 gets them."""
    a0, a1 = PLACES[where]
    with open(path, "rb") as fh:
        fh.seek(a0)
        text = fh.read(a1 - a0)
    out = []
    with open(probes) as fh:
        for p in map(json.loads, fh):
            if (where == "valid" and p["split"] != "valid") or (conds != "any" and p["cond"] not in conds.split(",")):
                continue
            at = p["at"]
            a = text.rfind(T.OPEN, 0, at)
            assert a >= 0 and text.find(b"</text>", a, at) < 0, "the answer is not in the text of a page"
            before, answer = T.plain(text[a + len(T.OPEN):at]), T.plain(text[at:at + p["length"]])
            assert before.endswith(" ")
            out.append((p, before[:-1], " " + answer))  # GPT-2 writes the space at the start of a word
    return out


def teach(model, tok, texts, dev, args, device, limit):
    """The teaching of tune153.py, step for step.  Leaves the kept epoch in the model."""
    rng = random.Random(args.seed)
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
    T.log("TUNE162 on %s: %d pages of the taught part of the school, %d tokens (%d pages cut to %d tokens), %d batches "
          "an epoch; %d answers of the dev half" % (device, len(rows), sum(map(len, rows)), cut, limit, len(batches),
                                                   len(dev)))
    model.eval()
    before = T.read(model, tok, dev, args.read_budget, limit, device)
    T.log("before the school, the dev half: " + T.WORDS % T.summary(before))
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
            ids, mask = ids.to(device), mask.to(device)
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
                T.log("  epoch %d: %d of %d batches, a token costs %.3f bits (%.0f s)" % (
                    epoch, n + 1, len(batches), loss_sum / tokens / math.log(2), time.time() - t0))
        model.eval()
        got = T.read(model, tok, dev, args.read_budget, limit, device)
        T.log("epoch %d taught (%.0f s): a token of the school costs %.3f bits; the dev half: %s" % (
            epoch, time.time() - t0, loss_sum / tokens / math.log(2), T.WORDS % T.summary(got)))
        if best is None or T.summary(got)[0] < best[0]:
            best = (T.summary(got)[0], epoch, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
    model.load_state_dict(best[2])
    model.eval()
    T.log("kept epoch %d of %d (the dev half: the answer costs %.2f bits)" % (best[1], args.epochs, best[0]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2", help="a name the hub knows or a folder with the files of GPT-2")
    ap.add_argument("--school", required=True, help="the school text of stage 145")
    ap.add_argument("--probes", required=True, help="where the answers of its real questions stand")
    ap.add_argument("--save", required=True, help="where the taught weights are kept; if there, nothing is taught")
    ap.add_argument("--out", required=True, help="the folder the lines of the answers go to")
    ap.add_argument("--read", nargs=5, action="append", default=[], metavar=("NAME", "TEXT", "PROBES", "WHERE", "CONDS"))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--budget", type=int, default=2048, help="tokens in a batch of the teaching, padding counted")
    ap.add_argument("--read-budget", type=int, default=12000)
    ap.add_argument("--pages", type=int, default=0, help="a quick check: only the first N pages are taught")
    ap.add_argument("--first", type=int, default=0, help="a quick check: only the first N answers of every way and half are read")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    for name, text, probes, where, conds in args.read:
        assert where in PLACES and os.path.exists(text) and os.path.exists(probes), (name, text, probes, where)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model).to(device)
    limit = model.config.n_positions
    if os.path.exists(args.save):
        model.load_state_dict(torch.load(args.save, map_location=device, weights_only=True))
        model.eval()
        T.log("TUNE162: the kept weights %s read, nothing is taught" % os.path.basename(args.save))
    else:
        texts = T.pages([args.school])
        if args.pages:
            texts = texts[:args.pages]
        dev = [it for it in items_of(args.school, args.probes, "valid", "any") if it[0]["part"] == "dev"]
        if args.first:
            dev = dev[:args.first]
        teach(model, tok, texts, dev, args, device, limit)
        torch.save(model.state_dict(), args.save + ".new")
        os.replace(args.save + ".new", args.save)
    os.makedirs(args.out, exist_ok=True)
    for name, text, probes, where, conds in args.read:
        out = os.path.join(args.out, "gpt162.%s.jsonl" % name)
        if os.path.exists(out):
            T.log("%s: read before" % name)
            continue
        items = items_of(text, probes, where, conds)
        if args.first:
            seen, some = {}, []
            for it in items:
                key = (it[0]["cond"], it[0]["part"])
                seen[key] = seen.get(key, 0) + 1
                if seen[key] <= args.first:
                    some.append(it)
            items = some
        got = T.read(model, tok, items, args.read_budget, limit, device)
        with open(out + ".new", "w") as fh:
            for (p, _, _), g in zip(items, got):
                fh.write(json.dumps(dict(uuid=p["uuid"], cond=p["cond"], part=p["part"], nth=p["nth"], **g)) + "\n")
        os.replace(out + ".new", out)
        ways = sorted({(p["cond"], p["part"]) for p, _, _ in items})
        for cond, part in ways:
            some = [g for (p, _, _), g in zip(items, got) if (p["cond"], p["part"]) == (cond, part)]
            T.log("%s, %s, the %s half, %d answers: %s" % (name, cond, part, len(some), T.WORDS % T.summary(some)))
    T.log("TUNE162 done")


if __name__ == "__main__":
    main()
