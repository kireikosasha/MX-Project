"""Stage 184: a reference of the weight class of the device.  A small BERT (Turc et al., 2019: the pre-trained
checkpoints of 2 layers of 128 numbers and of 4 layers of 256) is taught to give the begin and the end of the answer
in the page (Devlin et al., 2019) on the questions of the school of the device -- the questions of its five school
texts, by their numbers in SQuAD, with the paragraph and the place of the answer as SQuAD gives them -- and reads the
pages the device reads: the page and the question are cut from the texts of the device, so the reference gets the
same letters.  Its answer is a run of the page, scored as the answers of the device are (span175.scores_of).

    python -I bert184.py teach --model DIR --train train-v1.1.json --ids PROBES [PROBES ...] \
        --dev alone8 alone-probes.jsonl --gold gold.json --rate 3e-4 --epochs 4 --out tiny-3e-4.pt
    python -I bert184.py read --model DIR --weights tiny-3e-4.pt --name tiny --out DIR \
        --read alone alone8 alone-probes.jsonl [--read ...] [--part test]

teach keeps the epoch the dev half likes most (the exact match, then F1) and prints one line an epoch; read writes
DIR/bert184.NAME.TEXT.jsonl: the answer and its score for every question.
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
from transformers import BertConfig, BertForQuestionAnswering, BertTokenizerFast

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage162"))
sys.path.insert(0, os.path.join(HERE, "..", "stage175"))
import tune162 as M  # noqa: E402  (the pages and the questions as the texts of the device hold them)
import span175 as K  # noqa: E402  (the exact match and F1 by the rules of SQuAD)

T0 = time.time()


def log(s):
    print("%s (%.0f s)" % (s, time.time() - T0), flush=True)


def pretrained(folder):
    """The model with the pre-trained weights of the folder; the two numbers a token gets (begin, end) start anew."""
    model = BertForQuestionAnswering(BertConfig.from_json_file(os.path.join(folder, "config.json")))
    safe = os.path.join(folder, "model.safetensors")
    if os.path.exists(safe):
        from safetensors.torch import load_file
        kept = load_file(safe)
    else:
        kept = torch.load(os.path.join(folder, "pytorch_model.bin"), map_location="cpu", weights_only=True)
    kept = {k.replace("LayerNorm.gamma", "LayerNorm.weight").replace("LayerNorm.beta", "LayerNorm.bias"): v
            for k, v in kept.items()}
    own = model.state_dict()
    take = {k: v for k, v in kept.items() if k in own and own[k].shape == v.shape}
    new = sorted(k for k in own if k not in take and not k.endswith(("position_ids", "token_type_ids")))
    assert new == ["qa_outputs.bias", "qa_outputs.weight"], new
    model.load_state_dict(take, strict=False)
    return model


def pieces(folder):
    """The tokenizer of the folder.  It is asked for the folder, not for the file of the dictionary alone: given
    only the file, this transformers builds a dictionary of the five service tokens and every word is [UNK]."""
    tok = BertTokenizerFast.from_pretrained(folder, do_lower_case=True)
    with open(os.path.join(folder, "vocab.txt"), encoding="utf-8") as fh:
        lines = sum(1 for _ in fh)
    assert tok.vocab_size == lines, "the dictionary is not read: %d pieces of %d" % (tok.vocab_size, lines)
    seen = tok("The page is read.", add_special_tokens=False)["input_ids"]
    assert len(seen) == 5 and tok.unk_token_id not in seen, "the words of a page are not known: %s" % seen
    return tok


def school(path, ids):
    """(question, paragraph, begin, end) for the questions of a file of SQuAD whose numbers are in ids: the paragraph
    with its spaces made single (as text145.py writes it), the first answer at its place nearest to the place SQuAD
    gives.  Also how many of them were not found in their paragraph."""
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)["data"]
    out, lost = [], 0
    for article in data:
        for p in article["paragraphs"]:
            raw = p["context"]
            text = " ".join(raw.split())
            for q in p["qas"]:
                if q["id"] not in ids:
                    continue
                a = q["answers"][0]
                answer = " ".join(a["text"].split())
                want = len(" ".join(raw[:a["answer_start"]].split()))
                places, at = [], text.find(answer) if answer else -1
                while at >= 0:
                    places.append(at)
                    at = text.find(answer, at + 1)
                if not places:
                    lost += 1
                    continue
                begin = min(places, key=lambda i: abs(i - want))
                out.append((" ".join(q["question"].split()), text, begin, begin + len(answer)))
    return out, lost


def pages_of(text, probes, part=None):
    """(record, question, page) for every question of a text of the device: the page is the paragraph the device
    reads, the question is what stands after it, before the place of the answer."""
    out = []
    for p, before, _ in M.items_of(text, probes, "taught", "any"):
        if part and p["part"] != part:
            continue
        page, gap, question = before.rpartition("\n\n")
        assert gap and page and question and "\n\n" not in page, "a page is not a paragraph and a question"
        out.append((p, question, page))
    return out


def windows(tok, rows, longest, stride):
    """The windows of (question, page) rows: for every window the row it is of, the tokens, the kinds, and for every
    token its place in the page (begin, end; -1 outside the page)."""
    out = []
    for a in range(0, len(rows), 2000):
        part = rows[a:a + 2000]
        enc = tok([r[0] for r in part], [r[1] for r in part], truncation="only_second", max_length=longest,
                  stride=stride, return_overflowing_tokens=True, return_offsets_mapping=True)
        for i, row in enumerate(enc["overflow_to_sample_mapping"]):
            kinds = enc.sequence_ids(i)
            places = np.array([o if k == 1 else (-1, -1) for o, k in zip(enc["offset_mapping"][i], kinds)],
                              dtype=np.int32)
            out.append((a + row, np.array(enc["input_ids"][i], dtype=np.int64),
                        np.array(enc["token_type_ids"][i], dtype=np.int64), places))
    return out


def labels(win, begin, end):
    """The tokens the answer begins and ends at in a window; (0, 0) when the answer is not whole in the window."""
    places = win[3]
    inside = np.nonzero(places[:, 0] >= 0)[0]
    first, last = int(inside[0]), int(inside[-1])
    if places[first, 0] > begin or places[last, 1] < end:
        return 0, 0
    a = first
    while a <= last and places[a, 0] <= begin:
        a += 1
    b = last
    while b >= first and places[b, 1] >= end:
        b -= 1
    return a - 1, b + 1


def padded(rows, device):
    """A batch of windows of unequal length."""
    width = max(len(r[1]) for r in rows)
    ids = torch.zeros((len(rows), width), dtype=torch.long)
    kinds = torch.zeros((len(rows), width), dtype=torch.long)
    mask = torch.zeros((len(rows), width), dtype=torch.long)
    for j, r in enumerate(rows):
        n = len(r[1])
        ids[j, :n] = torch.from_numpy(r[1])
        kinds[j, :n] = torch.from_numpy(r[2])
        mask[j, :n] = 1
    return ids.to(device), kinds.to(device), mask.to(device)


@torch.no_grad()
def answers(model, tok, items, args, device):
    """For every (record, question, page): the run of the page the model likes most and its score -- the best sum of
    the number of a begin and the number of an end over the windows, the run no longer than --most tokens."""
    model.eval()
    wins = windows(tok, [(q, page) for _, q, page in items], args.longest, args.stride)
    order = sorted(range(len(wins)), key=lambda i: len(wins[i][1]))
    best = [(-1e30, "")] * len(items)
    done = 0
    while done < len(order):
        batch = [order[done]]
        while done + len(batch) < len(order) and len(wins[order[done + len(batch)]][1]) * (len(batch) + 1) <= args.budget:
            batch.append(order[done + len(batch)])
        done += len(batch)
        ids, kinds, mask = padded([wins[i] for i in batch], device)
        out = model(input_ids=ids, token_type_ids=kinds, attention_mask=mask)
        begins, ends = out.start_logits.cpu().numpy(), out.end_logits.cpu().numpy()
        for j, i in enumerate(batch):
            row, places = wins[i][0], wins[i][3]
            inside = places[:, 0] >= 0
            b = np.where(inside, begins[j, :len(places)], -1e30)
            e = np.where(inside, ends[j, :len(places)], -1e30)
            tops = [int(t) for t in np.argsort(-e)[:args.top] if inside[t]]
            for s in np.argsort(-b)[:args.top]:
                s = int(s)
                if not inside[s]:
                    continue
                for t in tops:
                    if s <= t < s + args.most:
                        score = float(b[s] + e[t])
                        if score > best[row][0]:
                            best[row] = (score, items[row][2][int(places[s, 0]):int(places[t, 1])])
    return best


def scored(items, best, gold):
    """The exact match and F1 of the answers, per cent, against every answer people gave."""
    em = f1 = 0.0
    for (p, _, _), (_, answer) in zip(items, best):
        a, b = K.scores_of(answer, gold[p["uuid"]])
        em, f1 = em + a, f1 + b
    return 100.0 * em / max(len(items), 1), 100.0 * f1 / max(len(items), 1)


def teach(args):
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    tok = pieces(args.model)
    model = pretrained(args.model)
    weights = sum(p.numel() for p in model.parameters())
    ids = set()
    for path in args.ids:
        with open(path) as fh:
            ids |= {p["uuid"] for p in map(json.loads, fh) if p["split"] != "valid"}
    rows, lost = school(args.train, ids)
    assert len(rows) + lost == len(ids), "%d questions of the school are not in %s" % (len(ids) - len(rows) - lost, args.train)
    wins = windows(tok, [(q, text) for q, text, _, _ in rows], args.longest, args.stride)
    marks = [labels(w, rows[w[0]][2], rows[w[0]][3]) for w in wins]
    with open(args.gold) as fh:
        gold = json.load(fh)
    dev = pages_of(args.dev[0], args.dev[1], "dev")
    if args.some:
        dev = dev[:args.some]
    log("BERT184 teach %s: %d weights; %d questions of the school (%d not found in their paragraph), %d windows of at "
        "most %d tokens (%d without the answer); %d questions of the dev half; the rate %g, %d epochs, %d windows a step"
        % (os.path.basename(args.out), weights, len(rows), lost, len(wins), args.longest,
           sum(m == (0, 0) for m in marks), len(dev), args.rate, args.epochs, args.batch))
    steps = args.epochs * ((len(wins) + args.batch - 1) // args.batch)
    if args.steps:
        steps = min(steps, args.epochs * args.steps)
    decay = [p for n, p in model.named_parameters() if p.ndim > 1]
    plain = [p for n, p in model.named_parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([dict(params=decay, weight_decay=0.01), dict(params=plain, weight_decay=0.0)], lr=args.rate)
    warm = max(1, steps // 10)
    plan = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (steps - s) / max(1, steps - warm)))
    device = torch.device("cpu")
    kept, step = None, 0
    for epoch in range(1, args.epochs + 1):
        order = list(range(len(wins)))
        rng.shuffle(order)
        batches = []
        for a in range(0, len(order), args.batch * 50):  # windows of a like length go together
            chunk = sorted(order[a:a + args.batch * 50], key=lambda i: len(wins[i][1]))
            batches += [chunk[b:b + args.batch] for b in range(0, len(chunk), args.batch)]
        rng.shuffle(batches)
        whole = len(batches)
        if args.steps:
            batches = batches[:args.steps]
        model.train()
        cost, t0 = 0.0, time.time()
        for n, batch in enumerate(batches):
            ids_, kinds, mask = padded([wins[i] for i in batch], device)
            out = model(input_ids=ids_, token_type_ids=kinds, attention_mask=mask,
                        start_positions=torch.tensor([marks[i][0] for i in batch]),
                        end_positions=torch.tensor([marks[i][1] for i in batch]))
            opt.zero_grad()
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            plan.step()
            cost += float(out.loss.detach())
            step += 1
            if n + 1 == 20 or (n + 1) % 500 == 0:
                log("  epoch %d: step %d of %d, %.2f s a step; a whole epoch of %d steps takes about %.0f minutes" % (
                    epoch, n + 1, len(batches), (time.time() - t0) / (n + 1), whole,
                    (time.time() - t0) / (n + 1) * whole / 60.0))
        em, f1 = scored(dev, answers(model, tok, dev, args, device), gold)
        log("BERT184 %s epoch %d of %d: the school costs %.3f; the dev half: the exact match %.2f %%, F1 %.2f %%" % (
            os.path.basename(args.out), epoch, args.epochs, cost / max(len(batches), 1), em, f1))
        if kept is None or (em, f1) > kept[:2]:
            kept = (em, f1, epoch)
            torch.save(model.state_dict(), args.out + ".new")
            os.replace(args.out + ".new", args.out)
    log("BERT184 teach done: %s kept epoch %d of %d (the dev half: the exact match %.2f %%, F1 %.2f %%); %d weights, "
        "the rate %g" % (os.path.basename(args.out), kept[2], args.epochs, kept[0], kept[1], weights, args.rate))


def read(args):
    tok = pieces(args.model)
    model = pretrained(args.model)
    model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
    device = torch.device("cpu")
    os.makedirs(args.out, exist_ok=True)
    for name, text, probes in args.read:
        out = os.path.join(args.out, "bert184.%s.%s.jsonl" % (args.name, name))
        items = pages_of(text, probes, args.part)
        if args.some:
            items = items[:args.some]
        t0 = time.time()
        best = answers(model, tok, items, args, device)
        with open(out + ".new", "w") as fh:
            for (p, _, _), (score, answer) in zip(items, best):
                fh.write(json.dumps(dict(uuid=p["uuid"], cond=p["cond"], part=p["part"], answer=answer,
                                         score=round(score, 4))) + "\n")
        os.replace(out + ".new", out)
        log("BERT184 %s reads %s: %d answers given, %.1f ms an answer: %s" % (
            args.name, name, len(items), 1000.0 * (time.time() - t0) / max(len(items), 1), out))
    log("BERT184 read done")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    for what in ("teach", "read"):
        sp = sub.add_parser(what)
        sp.add_argument("--model", required=True, help="the folder with config.json, vocab.txt and the weights")
        sp.add_argument("--longest", type=int, default=384, help="the tokens of a window at most")
        sp.add_argument("--stride", type=int, default=128, help="the tokens two windows of a long page share")
        sp.add_argument("--most", type=int, default=30, help="the tokens of an answer at most")
        sp.add_argument("--top", type=int, default=20, help="the begins and the ends that are tried in a window")
        sp.add_argument("--budget", type=int, default=24000, help="the tokens of a batch that is read")
        sp.add_argument("--some", type=int, default=0, help="a quick check: only the first N questions are read")
        if what == "teach":
            sp.add_argument("--train", required=True, help="train-v1.1.json of SQuAD")
            sp.add_argument("--ids", nargs="+", required=True, help="the probes of the school texts of the device")
            sp.add_argument("--dev", nargs=2, required=True, metavar=("TEXT", "PROBES"))
            sp.add_argument("--gold", required=True, help="every answer people gave (gold.json of stage 175)")
            sp.add_argument("--rate", type=float, required=True)
            sp.add_argument("--epochs", type=int, required=True)
            sp.add_argument("--batch", type=int, default=32)
            sp.add_argument("--steps", type=int, default=0, help="a quick check: only N steps an epoch")
            sp.add_argument("--seed", type=int, default=0)
            sp.add_argument("--out", required=True, help="the file the kept weights go to")
        else:
            sp.add_argument("--weights", required=True)
            sp.add_argument("--name", required=True)
            sp.add_argument("--out", required=True, help="the folder the answers go to")
            sp.add_argument("--read", nargs=3, action="append", required=True, metavar=("NAME", "TEXT", "PROBES"))
            sp.add_argument("--part", help="only the questions of this half")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    teach(args) if args.what == "teach" else read(args)


if __name__ == "__main__":
    main()
