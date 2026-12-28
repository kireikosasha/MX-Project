"""Stage 206: a ladder of frozen nets under one reader.

Stage 205 put the states of a small frozen BERT in the place of the states of the cell.  This program does the same
for any net of two kinds, on the processor or on a graphics card:

    both ways   a BERT (config model_type "bert"): the text is cut where the cell is asked -- before every answer
                and before its question -- and a cut part is read with the parts before it as its left side and
                nothing after it (enc205.py; the window is 384 pieces of words, kept for the last 256);
    one way     a GPT-2 (model_type "gpt2"): it reads from left to right as the cell does, so nothing is cut; a
                reading holds 512 pieces and is kept for its last 256, the readings are laid from the beginning
                of the text, so a state depends on nothing that stands after its place.

A place of the text gets what the net made of the last piece of a word that ends at the place or before it: the two
last layers side by side.  If that is wider than --width numbers (256, the width of the cell), a basis is counted
once on a school text (the command basis): every number is brought to zero mean and unit spread, the first --width
main directions are kept and each is scaled to unit spread; the states of every text are then written in that basis.
Nothing of a net is taught.

    python -I enc206.py basis  --model DIR --text TEXT --probes PROBES --out BASIS.npz [--width 256] [--bytes N]
    python -I enc206.py states --model DIR --text TEXT --probes PROBES --out FOLDER [--basis BASIS.npz] [--bytes N]

--device auto|cpu|cuda (auto: a card if there is one); --bytes N reads only the first N bytes of the test part.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.environ.get("MX_RESULTS") or os.path.join(HERE, "..")
os.environ.setdefault("MX_RESULTS", R)
sys.path.insert(0, os.path.join(R, "stage205"))
import enc205 as E  # noqa: E402  (the text, the cuts, the pieces of words, the readings; the cell on the path)

T0 = time.time()
ONE_WAY = (512, 256)  # the pieces a reading of a net that reads one way holds; how many of them it is kept for
BLOCK = 1 << 16  # a net that reads one way gets its pieces of words from blocks of about so many bytes


def log(s):
    print("%s (%.0f s)" % (s, time.time() - T0), flush=True)


def kind_of(folder):
    with open(os.path.join(folder, "config.json")) as fh:
        kind = json.load(fh).get("model_type", "bert")
    assert kind in ("bert", "gpt2"), "a net of the kind %r is not read here" % kind
    return "one" if kind == "gpt2" else "both"


def load(folder, device):
    """The kind of the net, its dictionary and the net as it was pre-trained."""
    kind = kind_of(folder)
    if kind == "one":
        from transformers import GPT2Model, GPT2TokenizerFast
        tok = GPT2TokenizerFast.from_pretrained(folder)
        model = GPT2Model.from_pretrained(folder).eval()
    else:
        tok = E.BertTokenizerFast.from_pretrained(folder, do_lower_case=True)
        model = E.net_of(folder)
    tok.model_max_length = 10 ** 9
    return kind, tok, model.to(device)


def device_of(name):
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name


def blocks_of(x, size=BLOCK):
    """Where a text read one way is cut for its dictionary: after a newline, about every `size` bytes."""
    nl = np.flatnonzero(np.asarray(x) == 10) + 1
    cuts, last = [], 0
    while last + size < len(x):
        k = np.searchsorted(nl, last + size)
        if k >= len(nl) or nl[k] >= len(x):
            break
        last = int(nl[k])
        cuts.append(last)
    return np.array(cuts, dtype=np.int64)


def pieces(kind, tok, x, probes):
    """The pieces of words of the text, the place after each, and what is read at once: (from, lo, hi)."""
    if kind == "both":
        cuts = E.cuts_of(x, probes)
        ids, ends, stops = E.pieces_of(tok, x, cuts)
        return ids, ends, E.chunks_of(stops), len(stops)
    ids, ends, _ = E.pieces_of(tok, x, blocks_of(x), batch=64)
    window, step = ONE_WAY  # from the beginning of the text: what a piece is read with depends on nothing after it
    chunks = [(max(0, min(len(ids), lo + step) - window), lo, min(len(ids), lo + step))
              for lo in range(0, len(ids), step)]
    return ids, ends, chunks, 1


@torch.no_grad()
def read(model, tok, kind, ids, chunks, device, take, budget=24000):
    """The net reads every chunk; take(numbers [m, 2H] on the device, float32) is called with what it made of the
    pieces a chunk is kept for and gives what is kept of them ([m, W] on the processor), or nothing."""
    order = sorted(range(len(chunks)), key=lambda i: chunks[i][2] - chunks[i][0])
    edge = 1 if kind == "both" else 0  # [CLS] before and [SEP] after
    cls, sep = (tok.cls_token_id, tok.sep_token_id) if edge else (0, 0)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    out, s, done, said = None, 0, 0, time.time()
    while s < len(order):
        n = 1
        while s + n < len(order) and (n + 1) * (chunks[order[s + n]][2] - chunks[order[s + n]][0] + 2) <= budget:
            n += 1
        group = [chunks[i] for i in order[s:s + n]]
        longest = max(hi - start for start, _, hi in group)
        inp = torch.full((n, longest + 2 * edge), pad, dtype=torch.long)
        mask = torch.zeros((n, longest + 2 * edge), dtype=torch.long)
        for b, (start, lo, hi) in enumerate(group):
            k = hi - start
            if edge:
                inp[b, 0], inp[b, k + 1] = cls, sep
            inp[b, edge:edge + k] = torch.from_numpy(ids[start:hi])
            mask[b, :k + 2 * edge] = 1
        got = model(input_ids=inp.to(device), attention_mask=mask.to(device), output_hidden_states=True)
        got = torch.cat(got.hidden_states[-2:], -1).float()
        rows = torch.cat([got[b, edge + lo - start:edge + hi - start] for b, (start, lo, hi) in enumerate(group)])
        kept = take(rows)
        if kept is not None:
            if out is None:
                out = np.zeros((len(ids), kept.shape[1]), dtype=np.float16)
            at = 0
            for start, lo, hi in group:
                out[lo:hi] = kept[at:at + hi - lo]
                at += hi - lo
        done += sum(hi - lo for _, lo, hi in group)
        s += n
        if time.time() - said > 60:
            said = time.time()
            log("  %d of %d pieces" % (done, len(ids)))
    assert done == len(ids), (done, len(ids))
    return out


def basis(args):
    device = device_of(args.device)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    kind, tok, model = load(args.model, device)
    wide = 2 * model.config.hidden_size
    if wide <= args.width:
        log("ENC206 %s is %d wide with its two layers: no basis is needed" % (
            os.path.basename(args.model.rstrip("/")), wide))
        return
    x, _ = E.text_of(args.text, args.bytes)
    ids, ends, chunks, parts = pieces(kind, tok, x, args.probes)
    total = dict(n=0, s1=torch.zeros(wide, dtype=torch.float64, device=device),
                 s2=torch.zeros((wide, wide), dtype=torch.float64, device=device))

    def take(rows):
        rows = rows.double()
        total["n"] += len(rows)
        total["s1"] += rows.sum(0)
        total["s2"] += rows.T @ rows
        return None

    read(model, tok, kind, ids, chunks, device, take)
    n = total["n"]
    mean = total["s1"] / n
    cov = total["s2"] / n - mean[:, None] * mean[None, :]
    spread = torch.sqrt(torch.clamp(torch.diagonal(cov), min=1e-12))
    val, vec = torch.linalg.eigh(cov / (spread[:, None] * spread[None, :]))
    top = torch.argsort(val, descending=True)[:args.width]
    held = float(val[top].sum() / val.sum())
    np.savez(args.out, mean=mean.cpu().numpy(), spread=spread.cpu().numpy(), turn=vec[:, top].T.cpu().numpy(),
             size=torch.sqrt(torch.clamp(val[top], min=1e-12)).cpu().numpy())
    log("ENC206 basis of %s on %s: %d pieces of words, the two last layers are %d numbers, the first %d main "
        "directions hold %.1f %% of the spread: %s" % (
            os.path.basename(args.model.rstrip("/")), os.path.basename(args.text), n, wide, args.width,
            100 * held, args.out))


def states(args):
    device = device_of(args.device)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    if os.path.exists(os.path.join(args.out, "done")):
        log("ENC206 %s is there" % args.out)
        return
    kind, tok, model = load(args.model, device)
    wide = 2 * model.config.hidden_size
    if args.basis:
        b = np.load(args.basis)
        mean, spread = (torch.from_numpy(b[k]).float().to(device) for k in ("mean", "spread"))
        turn = torch.from_numpy(b["turn"] / b["size"][:, None]).float().to(device)
        assert turn.shape[1] == wide, "the basis is of another net"

        def take(rows):
            return (((rows - mean) / spread) @ turn.T).cpu().numpy().astype(np.float16)
    else:
        assert wide <= args.width, "the net is %d wide with its two layers: count a basis first" % wide

        def take(rows):
            return rows.cpu().numpy().astype(np.float16)

    x, doc = E.text_of(args.text, args.bytes)
    ids, ends, chunks, parts = pieces(kind, tok, x, args.probes)
    log("%s: %d bytes, %d pieces of words in %d parts, %d readings on %s" % (
        os.path.basename(args.text), len(x), len(ids), parts, len(chunks), device))
    vec = read(model, tok, kind, ids, chunks, device, take)
    points = E.point141.Points(x, doc)
    places = points.places()
    last = np.searchsorted(ends, places, side="right") - 1  # the last piece that ends at the place or before it
    table = np.where(last[:, None] >= 0, vec[np.maximum(last, 0)], 0).astype(np.float16)
    row = np.full(len(x), -1, dtype=np.int64)
    row[places] = np.arange(len(places))
    points.doc, points.row = doc, row
    points.fill(np.zeros(len(x), dtype=np.float64), row, table)
    E.states144.save(args.out, points)
    words = len(points.words)
    log("ENC206 %s: %d bytes read by %s (%d weights, nothing taught; it reads %s), %d pieces of words (%.2f a word), "
        "%d points, %d words, %d states of %d numbers%s kept in %s" % (
            os.path.basename(args.text), len(x), os.path.basename(args.model.rstrip("/")),
            sum(p.numel() for p in model.parameters()), "one way" if kind == "one" else "both ways", len(ids),
            len(ids) / max(words, 1), len(points.at), words, len(table), table.shape[1],
            " (the basis of %s)" % os.path.basename(args.basis) if args.basis else "", args.out))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("basis", basis), ("states", states)):
        s = sub.add_parser(name)
        s.add_argument("--model", required=True, help="the folder of the pre-trained net")
        s.add_argument("--text", required=True)
        s.add_argument("--probes", required=True, help="where the answers of the text begin")
        s.add_argument("--out", required=True)
        s.add_argument("--width", type=int, default=256, help="the numbers of a state at most")
        s.add_argument("--bytes", type=int, default=0)
        s.add_argument("--device", default="auto")
        if name == "states":
            s.add_argument("--basis", default="", help="the basis the states are written in (the command basis)")
        s.set_defaults(fn=fn)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
