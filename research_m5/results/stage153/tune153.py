"""Stage 153, the reference that went to the whole school: GPT-2 small is taught as in stage 149 (tune149.py: the
usual aim of a language model, every token of every page; the same rate, the same batches), but on the taught parts
of all the school texts and on a graphics card if there is one.  Before the school and after every epoch it reads
the answers of the dev half as stage 149 does (the reading is that of stage139/gpt139.py, here with a device); the
epoch that reads the dev half cheapest is kept, and only with it the test half is read, once.

    python tune153.py --model gpt2 --schools SCHOOL8 [SCHOOL8-2 ...] --probes school-probes.jsonl --out gpt153.jsonl

--model is a name the hub knows or a folder with the files of the model.  The real questions stand in the megabyte
90..91 of the first school text.  With one school text this is what tune149.py does.
"""
import argparse
import json
import math
import os
import random
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MB = 10 ** 6
VALID = (90 * MB, 91 * MB)
TAUGHT = (95 * MB, 100 * MB)
OPEN = b'<text xml:space="preserve">'
HALF = math.log(0.5)
T0 = time.time()


def log(s):
    print("%s (%.0f s)" % (s, time.time() - T0), flush=True)


def plain(b):
    """The text as it was before enwik8 wrote it into XML."""
    return b.decode("utf-8").replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", '"').replace("&amp;", "&")


def pages(paths):
    """The texts of the pages of the taught parts of the school texts."""
    out = []
    for path in paths:
        with open(path, "rb") as fh:
            fh.seek(TAUGHT[0])
            text = fh.read(TAUGHT[1] - TAUGHT[0])
        at = 0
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


def questions(school, probes):
    """For every real question: its record, the text of the page before the answer and the answer, as GPT-2 gets
    them (stage145/gpt145.py)."""
    with open(school, "rb") as fh:
        fh.seek(VALID[0])
        text = fh.read(VALID[1] - VALID[0])
    out = []
    with open(probes) as fh:
        for p in map(json.loads, fh):
            if p["split"] != "valid":
                continue
            at = p["at"]
            a = text.rfind(OPEN, 0, at)
            assert a >= 0 and text.find(b"</text>", a, at) < 0, "the answer is not in the text of a page"
            before, answer = plain(text[a + len(OPEN):at]), plain(text[at:at + p["length"]])
            assert before.endswith(" ")
            out.append((p, before[:-1], " " + answer))  # GPT-2 writes the space at the start of a word
    return out


def read(model, tok, items, budget, limit, device):
    """For every item: the sum and the least of the log-probabilities of the tokens of the answer, whether every one
    of them is the likeliest token, and how many tokens the answer and the text before it take (gpt139.read)."""
    first = tok.bos_token_id
    rows = []
    for i, (_, before, answer) in enumerate(items):
        b, a = tok.encode(before), tok.encode(answer)
        assert a, "an empty answer"
        cut = max(0, len(b) - (limit - 1 - len(a)))
        rows.append((i, [first] + b[cut:], a, cut > 0))
    rows.sort(key=lambda r: len(r[1]) + len(r[2]))
    out = [None] * len(items)
    done = 0
    while done < len(rows):
        batch = [rows[done]]
        while done + len(batch) < len(rows):
            nxt = rows[done + len(batch)]
            if (len(nxt[1]) + len(nxt[2])) * (len(batch) + 1) > budget:
                break
            batch.append(nxt)
        width = max(len(r[1]) + len(r[2]) for r in batch)
        ids = torch.full((len(batch), width), first, dtype=torch.long)
        mask = torch.zeros((len(batch), width), dtype=torch.long)
        for j, (_, b, a, _) in enumerate(batch):
            ids[j, :len(b) + len(a)] = torch.tensor(b + a)
            mask[j, :len(b) + len(a)] = 1
        with torch.no_grad():
            hidden = model.transformer(input_ids=ids.to(device), attention_mask=mask.to(device)).last_hidden_state
            answers = [model.lm_head(hidden[j, len(b) - 1:len(b) + len(a) - 1]).cpu() for j, (_, b, a, _) in enumerate(batch)]
        for (i, b, a, was_cut), logits in zip(batch, answers):
            lp = torch.log_softmax(logits.double(), -1)
            got = lp[torch.arange(len(a)), torch.tensor(a)]
            out[i] = dict(sum=got.sum().item(), least=got.min().item(),
                          greedy=bool((lp.argmax(-1) == torch.tensor(a)).all()), tokens=len(a), before=len(b),
                          cut=was_cut)
        done += len(batch)
    return out


def summary(rows):
    sums = [g["sum"] for g in rows]
    return (-sum(sums) / len(sums) / math.log(2), 100.0 * sum(g["least"] > HALF for g in rows) / len(rows),
            100.0 * sum(s > HALF for s in sums) / len(sums), 100.0 * sum(g["greedy"] for g in rows) / len(rows))


WORDS = "the answer costs %.2f bits, every token more than a half %.1f %%, the whole answer more than a half %.1f %%, " \
        "every token the likeliest %.1f %%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2", help="a name the hub knows or a folder with the files of GPT-2")
    ap.add_argument("--schools", nargs="+", required=True, help="the school texts; the first holds the real questions")
    ap.add_argument("--probes", required=True, help="where the answers of the real questions stand")
    ap.add_argument("--out", required=True, help="where the lines of the answers go")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--budget", type=int, default=2048, help="tokens in a batch of the teaching, padding counted")
    ap.add_argument("--read-budget", type=int, default=12000)
    ap.add_argument("--pages", type=int, default=0, help="a quick check: only the first N pages are taught")
    ap.add_argument("--first", type=int, default=0, help="a quick check: only the first N answers of a half are read")
    ap.add_argument("--part", default="both", choices=("dev", "both"), help="dev: the test half is not read")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model).to(device)
    name = os.path.basename(args.model.rstrip("/"))
    limit = model.config.n_positions
    texts = pages(args.schools)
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
    items = questions(args.schools[0], args.probes)
    halves = {part: [it for it in items if it[0]["part"] == part] for part in ("dev", "test")}
    if args.first:
        halves = {part: its[:args.first] for part, its in halves.items()}
    log("TUNE153 %s on %s, %d weights: %d pages of the taught parts of %d school texts, %d tokens (%d pages cut to %d "
        "tokens), %d batches an epoch; %d answers of the dev half, %d of the test half" % (
            name, device, sum(p.numel() for p in model.parameters()), len(rows), len(args.schools),
            sum(map(len, rows)), cut, limit, len(batches), len(halves["dev"]), len(halves["test"])))
    model.eval()
    before = read(model, tok, halves["dev"], args.read_budget, limit, device)
    log("before the school, the dev half: " + WORDS % summary(before))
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
                log("  epoch %d: %d of %d batches, a token costs %.3f bits (%.0f s)" % (
                    epoch, n + 1, len(batches), loss_sum / tokens / math.log(2), time.time() - t0))
        model.eval()
        got = read(model, tok, halves["dev"], args.read_budget, limit, device)
        log("epoch %d taught (%.0f s): a token of the school costs %.3f bits; the dev half: %s" % (
            epoch, time.time() - t0, loss_sum / tokens / math.log(2), WORDS % summary(got)))
        if best is None or summary(got)[0] < best[0]:
            best = (summary(got)[0], epoch, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, got)
    model.load_state_dict(best[2])
    model.eval()
    log("kept epoch %d of %d (the dev half: the answer costs %.2f bits)" % (best[1], args.epochs, best[0]))
    out = {"dev": best[3]}
    if args.part == "both":
        out["test"] = read(model, tok, halves["test"], args.read_budget, limit, device)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out + ".new", "w") as fh:
        for part, got in out.items():
            for (p, _, _), g in zip(halves[part], got):
                fh.write(json.dumps(dict(uuid=p["uuid"], part=p["part"], nth=p["nth"], **g)) + "\n")
    os.replace(args.out + ".new", args.out)
    for part, got in out.items():
        print("%s half, %d answers: %s" % ((part, len(got), WORDS % summary(got))))
    log("TUNE153 %s done: %d school texts, kept epoch %d of %d" % (name, len(args.schools), best[1], args.epochs))


if __name__ == "__main__":
    main()
