"""Stage 153, a reference of the same weight: a transformer over bytes, about as many weights as the cell and both
readings of the pointer together (2.5 M), nothing else -- no memory of the corpus, no library, no search.

It is taught from scratch on the same 90 MB of enwik8 (the usual aim of a language model), then in the same school
texts (the taught pages, the bytes 95..100 MB of every school text, half of a batch; the other half is plain text of
enwik8), every byte of every page; after every pass over the school it reads the dev half of the real questions, and
the pass with the most answers written (then the cheapest answer) is kept -- as a pointer is chosen.  Then it reads
the real questions (the valid megabyte of the school text of stage 145) and the test of enwik8, and what it gives every
byte is kept in the form the pointers keep it, so the same measure applies: an answer is written if every byte of it
gets more than a half.

A text is read from its beginning in windows of --ctx bytes that step by half a window: a byte is predicted from at
least half a window of what stands before it (from all of it at the beginning of the text).

    python bytes153.py --enwik8 enwik8 --schools school8 school8-2 ... --probes school-probes.jsonl --work WORK
        [--layers 8 --dim 160 --heads 4 --ctx 2048 --batch 16 --passes 6 --school-passes 3 --device auto]

What is done is kept in WORK/bytes and not done again; the teaching goes on from where it stopped.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MB = 10 ** 6
TRAIN, VALID, TEST = 90 * MB, (90 * MB, 91 * MB), (95 * MB, 100 * MB)
LN2, HALF = math.log(2.0), math.log(0.5)


def log(text):
    print(text, flush=True)


def turn(x, cos, sin):
    """The pairs of numbers of a query or a key are turned by the place of the byte (rotary positions)."""
    a, b = x[..., 0::2], x[..., 1::2]
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    return torch.stack([a * cos - b * sin, a * sin + b * cos], -1).flatten(-2)


class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.proj = nn.Linear(dim, 3 * dim, bias=False), nn.Linear(dim, dim, bias=False)
        self.up, self.down = nn.Linear(dim, 4 * dim, bias=False), nn.Linear(4 * dim, dim, bias=False)

    def forward(self, x, cos, sin):
        b, t, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(turn(q, cos, sin), turn(k, cos, sin), v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(b, t, d))
        return x + self.down(F.gelu(self.up(self.n2(x))))


class Bytes(nn.Module):
    """A transformer over bytes: the byte comes in and goes out through the same table."""

    def __init__(self, layers=8, dim=160, heads=4, ctx=2048):
        super().__init__()
        assert dim % heads == 0 and (dim // heads) % 2 == 0
        self.shape = dict(layers=layers, dim=dim, heads=heads, ctx=ctx)
        self.table = nn.Embedding(256, dim)
        self.blocks = nn.ModuleList(Block(dim, heads) for _ in range(layers))
        self.last = nn.LayerNorm(dim)
        nn.init.normal_(self.table.weight, std=0.02)
        for name, p in self.named_parameters():
            if name.endswith(("proj.weight", "down.weight")):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * layers))
            elif p.dim() == 2 and "table" not in name:
                nn.init.normal_(p, std=0.02)
        half = dim // heads // 2
        angle = torch.arange(ctx)[:, None] / (10000.0 ** (torch.arange(half)[None] / half))
        self.register_buffer("cos", angle.cos(), persistent=False)
        self.register_buffer("sin", angle.sin(), persistent=False)

    def forward(self, idx):
        x = self.table(idx)
        t = idx.shape[1]
        cos, sin = self.cos[:t], self.sin[:t]
        for block in self.blocks:
            x = block(x, cos, sin)
        return F.linear(self.last(x), self.table.weight)


def windows(plain, schools, count, ctx, gen):
    """count windows of ctx + 1 bytes from places picked at random: all of them from the plain text, or, with school
    texts, half from the plain text and half from the school texts (a text is picked by its length)."""

    def take(text, n):
        at = torch.randint(0, len(text) - ctx - 1, (n,), generator=gen)
        return [text[a:a + ctx + 1] for a in at.tolist()]

    rows = take(plain, count - count // 2 if schools else count)
    if schools:
        sizes = torch.tensor([float(len(s) - ctx - 1) for s in schools])
        for i in torch.multinomial(sizes, count // 2, replacement=True, generator=gen).tolist():
            rows += take(schools[i], 1)
    return torch.stack(rows).long()


def scaler_of(device, amp):
    try:
        return torch.amp.GradScaler(device.type, enabled=amp)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=amp)


@torch.no_grad()
def read(model, part, device, amp, batch=32):
    """ln of what the model gives every byte of a text read from its beginning (a line end stands before it)."""
    ctx = model.shape["ctx"]
    seq = torch.from_numpy(np.concatenate([[10], np.frombuffer(part, np.uint8)]).astype(np.int64)).to(device)
    n, step = len(seq) - 1, ctx // 2
    out = torch.full((n,), float("nan"), device=device)
    starts, a = [], 0
    while True:
        starts.append(a)
        if a + ctx >= n:
            break
        a += step
    full = [a for a in starts if a + ctx <= n]
    rest = [a for a in starts if a + ctx > n]
    model.eval()

    def run(group, length):
        x = torch.stack([seq[a:a + length] for a in group])
        y = torch.stack([seq[a + 1:a + length + 1] for a in group])
        with torch.autocast(device_type=device.type, dtype=torch.float16 if amp else torch.bfloat16, enabled=amp):
            logits = model(x)
        lnp = F.log_softmax(logits.float(), -1).gather(2, y[..., None])[..., 0]
        for row, a in zip(lnp, group):
            new = 0 if a == 0 else ctx - step  # the first window gives all its bytes, a later one its second half
            out[a + new:a + length] = row[new:]

    for i in range(0, len(full), batch):
        run(full[i:i + batch], ctx)
    for a in rest:
        run([a], n - a)
    assert not torch.isnan(out).any()
    return out.double().cpu().numpy()


def score(out, probes):
    """As point148.score: the share of the answers written, the bits of an answer, the bits of a byte of the text."""
    written = [bool((out[p["at"]:p["at"] + p["length"]] > HALF).all()) for p in probes]
    bits = [-out[p["at"]:p["at"] + p["length"]].sum() / LN2 for p in probes]
    return 100.0 * float(np.mean(written)), float(np.mean(bits)), float(-out.mean() / LN2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enwik8", required=True)
    ap.add_argument("--schools", nargs="+", required=True, help="the school texts; the first is that of stage 145")
    ap.add_argument("--probes", required=True, help="school-probes.jsonl of the first school text")
    ap.add_argument("--work", required=True)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--dim", type=int, default=160)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--passes", type=float, default=6.0, help="passes over the 90 MB of enwik8")
    ap.add_argument("--school-passes", type=int, default=3, help="passes over the taught pages of the schools")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--school-lr", type=float, default=3e-4)
    ap.add_argument("--evals", type=int, default=6, help="how many times the valid text of enwik8 is read on the way")
    ap.add_argument("--save-every", type=int, default=500, help="steps between the kept states of the teaching")
    ap.add_argument("--steps", type=int, default=0, help="a trial: at most so many steps of each teaching")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto", help="auto: the card if there is one")
    args = ap.parse_args()
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    amp = device.type == "cuda"
    if amp:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    folder = os.path.join(args.work, "bytes")
    os.makedirs(folder, exist_ok=True)
    os.makedirs(os.path.join(args.work, "ll"), exist_ok=True)
    note_path = os.path.join(folder, "bytes.json")
    note = json.load(open(note_path)) if os.path.exists(note_path) else {}

    def keep_note():
        with open(note_path + ".new", "w") as fh:
            json.dump(note, fh, indent=1)
        os.replace(note_path + ".new", note_path)

    with open(args.enwik8, "rb") as fh:
        e8 = fh.read()
    assert len(e8) == 100 * MB, "not enwik8"
    train = torch.frombuffer(bytearray(e8[:TRAIN]), dtype=torch.uint8).to(device)
    schools, valid_text = [], None
    for i, path in enumerate(args.schools):
        with open(path, "rb") as fh:
            data = fh.read()
        assert len(data) == 100 * MB and data[:TRAIN] == e8[:TRAIN], "%s is not a school text" % path
        schools.append(torch.frombuffer(bytearray(data[TEST[0]:TEST[1]]), dtype=torch.uint8).to(device))
        if i == 0:
            valid_text = data[VALID[0]:VALID[1]]
        del data
    with open(args.probes) as fh:
        rows = [json.loads(line) for line in fh]
    dev = [p for p in rows if p["split"] == "valid" and p.get("part", "dev") == "dev" and p["in_passage"]]
    for p in rows:  # the bytes of an answer stand where the record says
        if p["split"] == "valid":
            assert valid_text[p["at"]:p["at"] + p["length"]] == p["obj"].encode(), "the probes are of another text"

    torch.manual_seed(args.seed)
    model = Bytes(args.layers, args.dim, args.heads, args.ctx).to(device)
    weights = sum(p.numel() for p in model.parameters())
    shape = dict(model.shape, batch=args.batch, passes=args.passes, school_passes=args.school_passes,
                 steps=args.steps)
    if note.get("shape", shape) != shape:
        raise SystemExit("WORK/bytes holds a model of another shape or another teaching: %s" % note["shape"])
    note.update(shape=shape, weights=weights)
    log("BYTES153: a transformer over bytes of %d weights (%d layers, width %d, %d heads, a context of %d bytes) on "
        "%s; %d school texts, %d dev answers" % (weights, args.layers, args.dim, args.heads, args.ctx, device,
                                                len(schools), len(dev)))
    gen = torch.Generator()

    def teach(name, texts, steps, lr, marks, on_mark):
        """steps of the teaching on windows of enwik8 (and, half of a batch, of the school texts); at the steps named
        in marks on_mark is called.  The state is kept every --save-every steps and at every mark; a teaching that
        was stopped goes on from the last state kept."""
        decay = [p for p in model.parameters() if p.dim() >= 2]
        other = [p for p in model.parameters() if p.dim() < 2]
        opt = torch.optim.AdamW([dict(params=decay, weight_decay=0.01), dict(params=other, weight_decay=0.0)],
                                lr=lr, betas=(0.9, 0.95))
        scaler = scaler_of(device, amp)
        path, start = os.path.join(folder, "bytes.%s.state" % name), 0
        if os.path.exists(path):
            k = torch.load(path, map_location=device, weights_only=True)
            model.load_state_dict(k["model"])
            opt.load_state_dict(k["opt"])
            scaler.load_state_dict(k["scaler"])
            start = k["step"]
            log("  the teaching goes on from the step %d of %d" % (start, steps))

        def keep(step):
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(), step=step),
                       path + ".new")
            os.replace(path + ".new", path)

        t0, warm, seen = time.time(), max(1, steps // 50), 0.0
        for step in range(start, steps):
            model.train()
            gen.manual_seed(args.seed * 1000003 + step * 7 + len(name))
            batch = windows(train, texts, args.batch, args.ctx, gen)
            rate = lr * min(1.0, (step + 1) / warm) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * step / steps)))
            for group in opt.param_groups:
                group["lr"] = rate
            with torch.autocast(device_type=device.type, dtype=torch.float16 if amp else torch.bfloat16, enabled=amp):
                logits = model(batch[:, :-1])
            loss = F.cross_entropy(logits.float().reshape(-1, 256), batch[:, 1:].reshape(-1))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            seen = loss.item() if step == start else 0.98 * seen + 0.02 * loss.item()
            if step - start == 20:
                per = (time.time() - t0) / 21
                log("  %.0f bytes a second; the %d steps left will take about %.0f minutes" % (
                    args.batch * args.ctx / per, steps - step, (steps - step) * per / 60))
            if (step + 1) in marks:
                on_mark(marks.index(step + 1) + 1, seen / LN2, time.time() - t0)
                keep(step + 1)
            elif (step + 1) % args.save_every == 0:
                keep(step + 1)
        return path

    # the language model on the 90 MB of enwik8
    lm_path = os.path.join(folder, "bytes.lm.pt")
    if not os.path.exists(lm_path):
        steps = max(1, int(round(args.passes * TRAIN / (args.batch * args.ctx))))
        steps = min(steps, args.steps) if args.steps else steps
        marks = sorted({max(1, int(round(steps * (i + 1) / args.evals))) for i in range(args.evals)})
        curve = note.setdefault("valid", [])

        def on_mark(number, bits, took):
            valid = float(-read(model, e8[VALID[0]:VALID[1]], device, amp).mean() / LN2)
            del curve[number - 1:]
            curve.append(valid)
            keep_note()
            log("  enwik8 %d of %d: the taught text %.4f bits a byte (running), valid %.4f (%.0f s)" % (
                number, len(marks), bits, valid, took))

        log("the language model: %d steps of %d windows of %d bytes (%.2f passes over the 90 MB)" % (
            steps, args.batch, args.ctx, steps * args.batch * args.ctx / TRAIN))
        state = teach("lm", [], steps, args.lr, marks, on_mark)
        torch.save(dict(model=model.state_dict(), shape=model.shape), lm_path + ".new")
        os.replace(lm_path + ".new", lm_path)
        os.remove(state)
    else:
        model.load_state_dict(torch.load(lm_path, map_location=device, weights_only=True)["model"])
    if "test_before" not in note:
        note["test_before"] = float(-read(model, e8[TEST[0]:TEST[1]], device, amp).mean() / LN2)
        note["dev_before"] = list(score(read(model, valid_text, device, amp), dev)[:2])
        keep_note()
    log("the language model: valid %s; the test of enwik8 %.4f bits a byte; the dev half before the school: written "
        "%.1f %%, an answer costs %.2f bits" % (" ".join("%.4f" % v for v in note.get("valid", [])),
                                                 note["test_before"], note["dev_before"][0], note["dev_before"][1]))

    # the school: the taught pages of every school text, half of a batch; the other half is plain text
    best_path = os.path.join(folder, "bytes.pt")
    if not note.get("school_done"):
        total = sum(len(s) - args.ctx - 1 for s in schools)
        steps = max(args.school_passes, int(round(args.school_passes * total / (args.batch // 2 * args.ctx))))
        steps = max(args.school_passes, min(steps, args.steps)) if args.steps else steps
        marks = sorted({max(1, int(round(steps * (i + 1) / args.school_passes))) for i in range(args.school_passes)})
        passes = note.setdefault("school", [])

        def on_mark(number, bits, took):
            mark = score(read(model, valid_text, device, amp), dev)
            del passes[number - 1:]
            passes.append(list(mark[:2]))
            best = max(range(len(passes)), key=lambda i: (passes[i][0], -passes[i][1]))
            if best == len(passes) - 1:
                torch.save(dict(model=model.state_dict(), shape=model.shape, kept=number), best_path + ".new")
                os.replace(best_path + ".new", best_path)
            note["kept"] = best + 1
            keep_note()
            log("  the school, pass %d of %d (%.0f s): the dev half: written %.1f %% of %d, an answer costs %.2f "
                "bits, all bytes %.4f" % (number, len(marks), took, mark[0], len(dev), mark[1], mark[2]))

        log("the school: %d steps, half of a window batch from the taught pages of %d texts (%.2f passes), half from "
            "enwik8" % (steps, len(schools), steps * (args.batch // 2) * args.ctx / total))
        state = teach("school", schools, steps, args.school_lr, marks, on_mark)
        note["school_done"] = True
        keep_note()
        os.remove(state)
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True)["model"])

    # the readings with the pass the dev half chose
    for name, part in (("squad-valid", valid_text), ("enwik8-test", e8[TEST[0]:TEST[1]])):
        path = os.path.join(args.work, "ll", "bytes.%s.npy" % name)
        if not os.path.exists(path):
            np.save(path, read(model, part, device, amp).astype(np.float32))
    note["test_after"] = float(-np.load(os.path.join(args.work, "ll", "bytes.enwik8-test.npy")).astype(np.float64).mean() / LN2)
    keep_note()
    log("BYTES153 done: %d weights; the school kept pass %d of %d (the dev half: %s); the test of enwik8 %.4f bits a "
        "byte before the school, %.4f after" % (
            weights, note["kept"], len(note["school"]),
            "; ".join("written %.1f %%, %.2f bits" % tuple(m) for m in note["school"]), note["test_before"],
            note["test_after"]))


if __name__ == "__main__":
    main()
