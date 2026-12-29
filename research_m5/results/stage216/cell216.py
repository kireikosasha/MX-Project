"""Stage 216: the cell of words of stage 209, taught on more text and made wider, on a graphics card if there is one.

The cell of words (cell209.py) is a small net of our own over a dictionary that is counted, not taught: one half
reads the words from left to right and tells which word comes next, the other reads from right to left and tells
which word stands before.  A word goes in as its numbers of enc208.py (its counted vector, its look, its letters)
with the signs beside it; to tell a word is to point at its counted vector and its letters among the words of the
batch.  Stage 209 taught it on 89 MB of text in 24 minutes of a processor, and over the dictionary and that net the
reader of the device answered more often than over the dictionary alone.  Here the same net is taught on as much
text as is asked for and as wide as is asked for:

    python cell216.py teach --text TEXT --vectors V.npz --out CELL.pt --bytes N [--look M] [--hidden H]
                            [--epochs E] [--device auto|cuda|cpu]
    python cell216.py states --cell CELL.pt --kind mix|net --vectors V.npz --text TEXT --probes PROBES
                             --out FOLDER [--bytes N] [--device auto|cuda|cpu]

teach reads the first N bytes of TEXT and keeps the next M (1 MB) for a look at how well the next word is told.
What is taught and how is what cell209.py does (the rows, the steps, the rate, the half of the rows that tell the
word by the first 52 numbers alone); what differs is where the numbers lie.  The words of the text, the signs
between them and the tables stay in the memory of the machine as small whole numbers (a word is the number of its
form, the signs before it are the number of a row of signs seen before), a step takes its rows from there, and only
the net is on the card.  The memory the school took at its peak is said in its last line.

states is states of cell209.py with the net on the card: the same 256 numbers for every place of the test part of
TEXT (see cell209.py), the same files.
"""
import argparse
import hashlib
import json
import os
import resource
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.environ.get("MX_RESULTS") or os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(R, "stage209"))
import cell209 as c  # noqa: E402  (it puts stage 144, 146, 208 on the path)
from cell209 import COUNTED, FRONT, SHAPE, SIDE, SIGNS, TOLD, MB, READS, Side, weights_of  # noqa: E402
import enc208  # noqa: E402
import point141  # noqa: E402
import states144  # noqa: E402

T0 = time.time()


def log(s):
    print("%s (%.0f s)" % (s, time.time() - T0), flush=True)


def device_of(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def sign_rows(x, at, since, chunk=1 << 20):
    """The signs before every word (signs_of of cell209.py) as the number of a row of signs, and the rows; the last
    row is a row of zeros: the signs after the last word of the text."""
    seen, rows = {}, []
    ids = np.empty(len(at), dtype=np.int32)
    for s in range(0, len(at), chunk):
        part = c.signs_of(x, at[s:s + chunk], since[s:s + chunk])
        uniq, inv = np.unique(part, axis=0, return_inverse=True)
        own = np.empty(len(uniq), dtype=np.int32)
        for i, row in enumerate(uniq):
            key = row.tobytes()
            u = seen.get(key)
            if u is None:
                u = seen[key] = len(rows)
                rows.append(row)
            own[i] = u
        ids[s:s + chunk] = own[np.asarray(inv).reshape(-1)]
    rows.append(np.zeros(SIGNS, dtype=np.uint8))
    return ids, np.stack(rows)


def teach(args):
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    torch.manual_seed(args.seed)
    dev = device_of(args.device)
    cut, end = args.bytes, args.bytes + args.look
    with open(args.text, "rb") as fh:
        data = fh.read(end)
    assert len(data) == end, "the text is shorter than %d bytes" % end
    x = np.frombuffer(data, dtype=np.uint8)
    at, run = c.words_at(x)
    which, table, low_of, lows, share = c.forms_of(x, at, run, args.vectors)
    tok = which.astype(np.int32)
    low = low_of[which].astype(np.int32)
    del which
    since = np.concatenate([at[:1], at[:-1] + run[:-1]])
    del run
    sign, signs = sign_rows(x, at, since)  # before every word: the signs between the word before it and it
    zero = len(signs) - 1
    n = int(np.searchsorted(at, cut))  # the words that are taught; the rest are for the look
    every = len(at)
    log("CELL216 teach on %s: %d bytes of %s (sha256 %s), %d words, %d different as they are written, %d in lower "
        "case; a word has a counted vector at %.1f %% of the places; %d words are taught, %d are kept for the look; "
        "%d different rows of signs" % (
            dev.type, cut, os.path.basename(args.text), hashlib.sha256(data[:cut]).hexdigest()[:16], every,
            len(table), lows, 100 * share, n, every - n, len(signs)))
    told = c.told_of(table, low_of, lows)
    del data, x, at, since

    def take(way, lo, hi, pos):
        """The words at the places pos of the words lo..hi-1 in the order a half reads them: the form of each, the
        row of signs that goes in with it, the word it is in lower case."""
        if way == "left":  # from left to right: a word goes in with the signs before it
            j = lo + pos
            return tok[j], sign[j], low[j]
        j = hi - 1 - pos  # from right to left: a word goes in with the signs after it
        nxt = j + 1
        return tok[j], np.where(nxt < every, sign[np.minimum(nxt, every - 1)], zero), low[j]

    def batch(way, lo, hi, idx):
        words, gaps, _ = take(way, lo, hi, idx)
        feed = np.concatenate([table[words], signs[gaps].astype(np.float32) / 16.0], -1)
        return torch.from_numpy(feed).to(dev)

    front = torch.cat([torch.ones(FRONT), torch.zeros(SIDE - FRONT)]).to(dev)

    def cost(model, pred, aim):
        """Bits to tell the next word among the different words the batch tells; how often it is the first."""
        cands, inv = np.unique(aim.reshape(-1), return_inverse=True)
        inv = torch.from_numpy(np.asarray(inv).reshape(-1).astype(np.int64)).to(dev)
        logits = model.word(pred).reshape(-1, TOLD) @ torch.from_numpy(told[cands]).to(dev).t()
        hits = (logits.detach().argmax(-1) == inv).float().mean()
        return F.cross_entropy(logits, inv) / np.log(2), hits

    @torch.no_grad()
    def look(model, way, streams=16):
        m = (every - n - 1) // streams
        base = np.arange(streams) * m
        h, bits, first, less, steps = None, 0.0, 0.0, 0.0, 0
        for s in range(0, m - args.span, args.span):
            idx = base[:, None] + s + np.arange(args.span)[None, :]
            pred, h = model(batch(way, n, every, idx), h)
            aim = take(way, n, every, idx + 1)[2]
            b, f = cost(model, pred, aim)
            bits, first, steps = bits + b.item(), first + f.item(), steps + 1
            less += cost(model, pred * front, aim)[0].item()
        return bits / max(steps, 1), 100 * first / max(steps, 1), less / max(steps, 1)

    kept = {"shape": dict(hidden=args.hidden, side=SIDE), "front": FRONT, "log": [],
            "taught": dict(bytes=cut, epochs=args.epochs, text=os.path.basename(args.text))}
    for way in ("left", "right"):
        model = Side(args.hidden, SIDE).to(dev)
        m = (n - 1 - args.span) // args.batch
        per = m // args.span  # the steps of one epoch
        total = max(int(args.epochs * per), 1)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: 1.0 - 0.9 * i / total)
        reset = args.reset if way == "right" else 0.0  # the half that reads backwards begins anew at every cut
        log("CELL216 the half that reads %s: %d weights (the net %d, its 108 numbers %d, the telling of a "
            "word %d); %d steps of %d rows of %d words, %.2f epochs, the rate %g falling to a tenth%s" % (
                READS[way], weights_of(model), weights_of(model.gru), weights_of(model.down), weights_of(model.word),
                total, args.batch, args.span, args.epochs, args.lr,
                "; a row begins anew with the chance %.2f" % reset if reset else ""))
        base = np.arange(args.batch) * m
        h, seen, bits, first, said, shift = None, 0, 0.0, 0.0, time.time(), 0
        for step in range(total):
            s = (step % per) * args.span
            if s == 0:
                h = None
                shift = int(torch.randint(0, args.span, (1,)))  # every epoch cuts the rows at other places
            idx = base[:, None] + shift + s + np.arange(args.span)[None, :]
            if h is not None and reset:
                h = h * (torch.rand(1, args.batch, 1) >= reset).to(dev)
            pred, h = model(batch(way, 0, n, idx), h)
            h = h.detach()
            short = (torch.rand(args.batch, 1, 1) < 0.5).to(dev)  # these rows tell the word by the first numbers
            b, f = cost(model, torch.where(short, pred * front, pred), take(way, 0, n, idx + 1)[2])
            opt.zero_grad()
            b.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            seen, bits, first = seen + 1, bits + b.item(), first + f.item()
            if (step + 1) % per == 0 or step + 1 == total or time.time() - said > 300:
                line = "%s, step %d of %d (%.2f epochs): %.3f bits to tell the next word among those of the " \
                       "batch, it is the first %.1f %% of the time" % (
                           READS[way], step + 1, total, (step + 1) / per, bits / seen, 100 * first / seen)
                if (step + 1) % per == 0 or step + 1 == total:
                    model.eval()
                    line += "; on the kept words %.3f bits, the first %.1f %% of the time; by the first " \
                            "52 numbers alone %.3f bits" % look(model, way)
                    model.train()
                log(line)
                kept["log"].append(line)
                seen, bits, first, said = 0, 0.0, 0.0, time.time()
        kept[way] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        kept["weights-" + way] = weights_of(model)
    torch.save(kept, args.out + ".part")
    os.replace(args.out + ".part", args.out)
    log("CELL216 teach done: %s kept, %d weights in the two halves (a dictionary of counted vectors and of letters "
        "is outside them); the memory of the machine at its peak: %d MB" % (
            os.path.basename(args.out), kept["weights-left"] + kept["weights-right"],
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024))


@torch.no_grad()
def read_left(model, feed, dev, chunk=4096):
    """The left half reads all the words in their order: what it made after every word, [words, 108]."""
    out = np.zeros((len(feed), SIDE), dtype=np.float32)
    h = None
    for s in range(0, len(feed), chunk):
        got, h = model(torch.from_numpy(feed[s:s + chunk])[None].to(dev), h)
        out[s:s + chunk] = got[0].cpu().numpy()
    return out


@torch.no_grad()
def read_right(model, feed, part, dev, budget=1 << 16):
    """The right half reads every cut part from its end backwards: what it made at every word (of the word and of
    the words after it in its part), [words, 108]."""
    out = np.zeros((len(feed), SIDE), dtype=np.float32)
    if not len(feed):
        return out
    first = np.flatnonzero(np.concatenate([[True], part[1:] != part[:-1]]))  # the first word of every part
    size = np.diff(np.concatenate([first, [len(feed)]]))
    order = np.argsort(-size, kind="stable")
    s = 0
    while s < len(order):
        longest = int(size[order[s]])
        n = max(min(budget // longest, len(order) - s), 1)
        rows = order[s:s + n]
        lens = size[rows]
        t = np.arange(longest)[None, :]
        idx = first[rows][:, None] + lens[:, None] - 1 - t  # from the last word of a part backwards
        on = t < lens[:, None]
        x = torch.from_numpy(feed[np.where(on, idx, 0)] * on[..., None]).to(dev)
        packed = nn.utils.rnn.pack_padded_sequence(x, torch.from_numpy(lens), batch_first=True, enforce_sorted=True)
        y, _ = model.gru(packed)
        y = nn.utils.rnn.pad_packed_sequence(y, batch_first=True, total_length=longest)[0]
        got = torch.tanh(model.down(y)).cpu().numpy()
        out[idx[on]] = got[on]
        s += n
    return out


def states(args):
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    if os.path.exists(os.path.join(args.out, "done")):
        log("CELL216 %s is there" % args.out)
        return
    dev = device_of(args.device)
    x, doc = enc208.text_of(args.text, args.bytes)
    n = len(x)
    halves, kept = c.cell_of(args.cell)
    for way in halves:
        halves[way].to(dev)
    points = point141.Points(x, doc)
    at, run = points.at[points.words], points.run[points.words]
    ends = points.ends
    which, table, _, _, share = c.forms_of(x, at, run, args.vectors)
    # the cuts: where an answer begins and where its line begins (enc205.py)
    raw, cuts = x.tobytes(), {0, n}
    with open(args.probes) as fh:
        for line in fh:
            a = int(json.loads(line)["at"])
            if 0 < a < n:
                cuts.add(a)
                cuts.add(raw.rfind(b"\n", 0, a) + 1)
    bounds = np.array(sorted(cuts), dtype=np.int64)
    # what goes in with a word: to the left half the signs before it, to the right half the signs after it (as far
    # as its part goes)
    since = np.concatenate([at[:1], ends[:-1]])
    before = c.signs_of(x, at, since)
    nxt = np.concatenate([at[1:], [n]])
    stop = np.minimum(nxt, bounds[np.minimum(np.searchsorted(bounds, ends, side="left"), len(bounds) - 1)])
    after = c.signs_of(x, stop, ends)
    words = table[which]
    left = read_left(halves["left"], np.concatenate([words, before.astype(np.float32) / 16.0], 1), dev)
    part = np.searchsorted(bounds, at, side="right") - 1  # the cut part a word begins in
    right = read_right(halves["right"], np.concatenate([words, after.astype(np.float32) / 16.0], 1), part, dev)
    # the state of every place
    places = points.places()
    last = np.searchsorted(ends, places, side="right") - 1  # the last word that ends at the place or before it
    nextw = np.searchsorted(at, places, side="left")  # the first word that begins at the place or after it
    wall = bounds[np.minimum(np.searchsorted(bounds, places, side="left"), len(bounds) - 1)]  # the next cut
    sees = (nextw < len(at)) & (at[np.minimum(nextw, len(at) - 1)] < wall)
    tab = np.zeros((len(places), enc208.WIDTH), dtype=np.float16)
    ok = last >= 0
    if args.kind == "mix":  # the word itself as enc208.py tells it, the net in the place of its letters
        own = COUNTED + SHAPE
        tab[ok, :own] = words[last[ok], :own]
        tab[ok, own:own + FRONT] = left[last[ok], :FRONT]
        tab[sees, own + FRONT:own + 2 * FRONT] = right[nextw[sees], :FRONT]
    else:
        tab[ok, :SIDE] = left[last[ok]]
        tab[sees, SIDE:2 * SIDE] = right[nextw[sees]]
    tab[:, 2 * SIDE:] = c.signs_of(x, places, np.where(ok, ends[np.maximum(last, 0)], places)).astype(
        np.float32) / 16.0
    row = np.full(n, -1, dtype=np.int64)
    row[places] = np.arange(len(places))
    points.doc, points.row = doc, row
    points.fill(np.zeros(n, dtype=np.float64), row, tab)
    states144.save(args.out, points)
    log("CELL216 %s: %d bytes read on %s by the cell of words %s (%d weights; %s), cut in %d parts; %d points, %d "
        "words, %d different as they are written; a word has a counted vector at %.1f %% of the places; %d states "
        "of %d numbers kept in %s" % (
            os.path.basename(args.text), n, dev.type, os.path.basename(args.cell),
            kept["weights-left"] + kept["weights-right"],
            {"net": "both halves, 108 numbers of each",
             "mix": "the first 52 numbers of each half beside the counted vector and the look of the word"}[args.kind],
            len(bounds) - 1, len(points.at), len(at),
            len(table), 100 * share, len(tab), tab.shape[1], args.out))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("teach")
    t.add_argument("--text", required=True, help="plain text: its first bytes are taught")
    t.add_argument("--vectors", required=True, help="ids, vec of words counted by kind201.py")
    t.add_argument("--out", required=True)
    t.add_argument("--bytes", type=int, required=True, help="so many first bytes of the text are taught")
    t.add_argument("--look", type=int, default=MB, help="so many bytes after them are kept for the look")
    t.add_argument("--hidden", type=int, default=256)
    t.add_argument("--batch", type=int, default=64, help="the rows of a step")
    t.add_argument("--span", type=int, default=64, help="the words of a row")
    t.add_argument("--epochs", type=float, default=2.0)
    t.add_argument("--lr", type=float, default=2e-3)
    t.add_argument("--reset", type=float, default=0.5,
                   help="the chance that a row of the half that reads backwards begins anew at a step")
    t.add_argument("--seed", type=int, default=209)
    t.add_argument("--device", default="auto")
    t.set_defaults(fn=teach)
    s = sub.add_parser("states")
    s.add_argument("--cell", required=True)
    s.add_argument("--kind", choices=("net", "mix"), required=True)
    s.add_argument("--vectors", required=True)
    s.add_argument("--text", required=True)
    s.add_argument("--probes", required=True,
                   help="where the answers of the text begin: the text is cut there and before their questions")
    s.add_argument("--out", required=True)
    s.add_argument("--bytes", type=int, default=0)
    s.add_argument("--device", default="auto")
    s.set_defaults(fn=states)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
