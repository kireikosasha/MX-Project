"""Stage 209: a cell that reads words -- a small net of our own over a dictionary that is counted, not taught.

The cell of the device reads bytes (1 364 441 weights); a small BERT keeps most of its weights in a table of pieces
of words (BERT-tiny: 3.9 of 4.4 million).  Stage 208 put in the place of a net what can be said of a word with
nothing taught: its vector counted from the library, its look, its letters, the signs before it (enc208.py).  Here a
small net reads those numbers, a word after a word, and is taught on plain text with no questions: one half reads
from left to right and tells which word comes next, the other reads from right to left and tells which word stands
before.  The dictionary stays outside the weights: a word goes in as its numbers of enc208.py, and to tell a word is
to point at its counted vector and its letters among the words of the batch.

    python cell209.py teach --text TEXT --vectors V.npz --out CELL.pt [--bytes N] [--epochs E]
    python cell209.py states --cell CELL.pt --kind net|mix|one --vectors V.npz --text TEXT --probes PROBES
                             --out FOLDER [--bytes N]

teach reads the first 89 MB of TEXT (the part of enwik8 the cell of the device has read, less its last MB, which is
kept for a look at how well the next word is told); --bytes N reads the first N bytes instead and keeps the next
tenth of N for the look.  A half gives 108 numbers; in half of the rows of a step the word is told by the first 52
of them alone, so the first 52 are a smaller output of the same half.

states keeps, where states144.py keeps the states of the cell, 256 numbers for every place of the test part of TEXT.
With --kind net, the net alone:

    left    108 numbers: what the half that reads from left to right made of all the words that end at the place or
            before it
    right   108 numbers: what the other half made of the words that begin at the place or after it, up to the next
            cut; zeros at a place that is a cut (and everywhere with --kind one)
    signs   40 numbers, as in enc208.py: the signs between the last word and the place

With --kind mix, the state of enc208.py (kind words) with the net in the place of the letters:

    counted 100 numbers and shape 12 numbers of the last word that ends at the place or before it, as in enc208.py
    left    the first 52 numbers of the left half
    right   the first 52 numbers of the right half
    signs   40 numbers

The text is cut where the cell is asked, as in enc205.py: where an answer begins and where its line -- the question
-- begins.  So a page is read without the question under it, a question is read after its page, and no place sees
the answer that stands after its question.
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.environ.get("MX_RESULTS") or os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(R, "stage144"))
sys.path.insert(0, os.path.join(R, "stage146"))
sys.path.insert(0, os.path.join(R, "stage208"))
import states144  # noqa: E402  (it puts the stages of the cell on the path)
import point146  # noqa: E402
import enc208  # noqa: E402

point141 = states144.point141
T0 = time.time()
MB = 1000 * 1000
COUNTED, SHAPE, LETTERS, SIGNS, WORD = enc208.COUNTED, enc208.SHAPE, enc208.LETTERS, enc208.SIGNS, enc208.WORD
SIDE = 108  # the numbers a half of the cell gives to a state
FRONT = 52  # the first numbers of a half that tell a word alone in half of the rows: its smaller output
TOLD = COUNTED + LETTERS  # what a word is told by: its counted vector and its letters
MARKS = len(enc208.MARKS) + 1
READS = {"left": "from left to right", "right": "from right to left"}
assert 2 * SIDE + SIGNS == COUNTED + SHAPE + 2 * FRONT + SIGNS == enc208.WIDTH == 256


def log(s):
    print("%s (%.0f s)" % (s, time.time() - T0), flush=True)


def words_at(x):
    """Where the words of a text begin and how long they are -- the words of point141.Points."""
    n = len(x)
    w = point141.IS_WORD[x]
    at = np.flatnonzero(w & ~np.concatenate([[False], w[:-1]]))
    stops = np.concatenate([np.flatnonzero(~w), [n]])
    run = stops[np.searchsorted(stops, at)] - at
    ok = (run <= point141.MAXLEN) & (at + run <= n - 1)
    return at[ok], run[ok]


def forms_of(x, at, run, vectors, chunk=1 << 20):
    """The words as they are written: which of the different ones each is; the numbers of every different one, as
    enc208.py gives them -- [counted | shape | letters]; which word in lower case every different one is; how many
    of those there are; the share of the words that have a counted vector."""
    raw = x.tobytes()
    seen, lows, first, low = {}, {}, [], []
    which = np.empty(len(at), dtype=np.int64)
    for s in range(0, len(at), chunk):
        for i, (a, r) in enumerate(zip(at[s:s + chunk].tolist(), run[s:s + chunk].tolist()), s):
            w = raw[a:a + r]
            u = seen.get(w)
            if u is None:
                u = seen[w] = len(seen)
                first.append(i)  # where the word stands for the first time
                low.append(lows.setdefault(w.lower(), len(lows)))
            which[i] = u
    first, low = np.array(first, dtype=np.int64), np.array(low, dtype=np.int64)
    table = np.zeros((len(seen), WORD), dtype=np.float32)
    for w, u in seen.items():
        table[u, COUNTED:COUNTED + SHAPE] = enc208.shape_of(w)
        table[u, COUNTED + SHAPE:] = enc208.SCALE * enc208.letters_of(w)
    k = np.load(vectors)
    assert k["vec"].shape[1] == COUNTED, "the counted vectors are %d numbers wide" % k["vec"].shape[1]
    order = np.argsort(k["ids"], kind="stable")
    ids = k["ids"][order]
    own = point146.word_ids(x, at[first], run[first])  # the number of a word: of its bytes in lower case
    pos = np.minimum(np.searchsorted(ids, own), len(ids) - 1)
    hit = ids[pos] == own
    vec = k["vec"][order[pos[hit]]].astype(np.float32)
    table[hit, :COUNTED] = enc208.SCALE * vec / np.maximum(np.sqrt((vec * vec).sum(1, keepdims=True)), 1e-6)
    return which, table, low, len(lows), float(hit[which].mean()) if len(which) else 0.0


def told_of(table, low, count):
    """What a word in lower case is told by: its counted vector and its letters, each of the length 1 (or zeros)."""
    _, one = np.unique(low, return_index=True)  # a way to write each of them
    assert len(one) == count
    return np.concatenate([table[one, :COUNTED], table[one, COUNTED + SHAPE:]], 1) / enc208.SCALE


def signs_of(x, places, since, chunk=1 << 20):
    """The signs between `since` (the end of the last word) and a place, as enc208.py counts them: [places, 40], in
    sixteenths (a count of one is 8, of two and more 16; the length of the gap; three marks of 16)."""
    out = np.zeros((len(places), SIGNS), dtype=np.uint8)
    gap_max, bucket = enc208.GAP, enc208.BUCKET
    for s in range(0, len(places), chunk):
        p = places[s:s + chunk]
        gap = p - since[s:s + chunk]
        assert (gap >= 0).all()
        count = np.zeros((len(p), MARKS), dtype=np.float32)
        for j in range(gap_max):
            rows = np.flatnonzero(gap > j)
            if not len(rows):
                break
            np.add.at(count, (rows, bucket[x[p[rows] - 1 - j]]), 1.0)
        part = out[s:s + chunk]
        part[:, :MARKS] = (np.minimum(count, 2.0) * 8).astype(np.uint8)
        part[:, MARKS] = np.minimum(gap, gap_max)
        part[:, MARKS + 1] = 16 * ((gap == 1) & (count[:, bucket[32]] == 1))
        part[:, MARKS + 2] = 16 * (count[:, bucket[10]] >= 2)
        part[:, MARKS + 3] = 16 * (gap > gap_max)
    return out


class Side(nn.Module):
    """A half of the cell: it reads a word after a word one way and tells which word comes next."""

    def __init__(self, hidden=256, side=SIDE):
        super().__init__()
        self.gru = nn.GRU(WORD + SIGNS, hidden, batch_first=True)
        self.down = nn.Linear(hidden, side)
        self.word = nn.Linear(side, TOLD, bias=False)

    def forward(self, x, h=None):
        y, h = self.gru(x, h)
        return torch.tanh(self.down(y)), h


def weights_of(m):
    return sum(p.numel() for p in m.parameters())


def teach(args):
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    torch.manual_seed(args.seed)
    with open(args.text, "rb") as fh:
        if args.bytes:
            cut, end = args.bytes, args.bytes + args.bytes // 10
        else:
            cut, end = 89 * MB, 90 * MB
        data = fh.read(end)
    assert len(data) == end, "the text is shorter than %d bytes" % end
    x = np.frombuffer(data, dtype=np.uint8)
    at, run = words_at(x)
    which, table, low_of, lows, share = forms_of(x, at, run, args.vectors)
    since = np.concatenate([at[:1], at[:-1] + run[:-1]])
    signs = signs_of(x, at, since)  # before every word: the signs between the word before it and it
    n = int(np.searchsorted(at, cut))  # the words that are taught; the rest are for the look
    log("CELL209 teach: %d bytes of %s (sha256 %s), %d words, %d different as they are written, %d in lower case; a "
        "word has a counted vector at %.1f %% of the places; %d words are taught, %d are kept for the look" % (
            cut, os.path.basename(args.text), hashlib.sha256(data[:cut]).hexdigest()[:16], len(at), len(table), lows,
            100 * share, n, len(at) - n))
    del data
    wtab = torch.from_numpy(table)
    told = torch.from_numpy(told_of(table, low_of, lows))
    tok = torch.from_numpy(which)
    low = torch.from_numpy(low_of[which])
    sg = torch.from_numpy(signs)
    after = torch.cat([sg[1:], torch.zeros_like(sg[:1])])  # after every word: the signs between it and the next

    def stream(lo, hi, way):
        """The words lo..hi-1 in the order a half reads them, the signs that go in with each, the word to tell."""
        if way == "left":  # from left to right: a word with the signs before it tells the next word
            return tok[lo:hi], sg[lo:hi], low[lo:hi]
        return tok[lo:hi].flip(0), after[lo:hi].flip(0), low[lo:hi].flip(0)

    def batch(words, gaps, idx):
        return torch.cat([wtab[words[idx]], gaps[idx].float() / 16.0], -1)

    front = torch.cat([torch.ones(FRONT), torch.zeros(SIDE - FRONT)])

    def cost(model, pred, aim):
        """Bits to tell the next word among the different words the batch tells; how often it is the first."""
        cands, inv = torch.unique(aim.reshape(-1), return_inverse=True)
        logits = model.word(pred).reshape(-1, TOLD) @ told[cands].t()
        hits = (logits.detach().argmax(-1) == inv).float().mean()
        return F.cross_entropy(logits, inv) / np.log(2), hits, len(cands)

    @torch.no_grad()
    def look(model, way, streams=16):
        words, gaps, aims = stream(n, len(at), way)
        m = (len(words) - 1) // streams
        base = torch.arange(streams) * m
        h, bits, first, less, steps = None, 0.0, 0.0, 0.0, 0
        for s in range(0, m - args.span, args.span):
            idx = base[:, None] + s + torch.arange(args.span)[None, :]
            pred, h = model(batch(words, gaps, idx), h)
            b, f, _ = cost(model, pred, aims[idx + 1])
            bits, first, steps = bits + b.item(), first + f.item(), steps + 1
            less += cost(model, pred * front, aims[idx + 1])[0].item()
        return bits / max(steps, 1), 100 * first / max(steps, 1), less / max(steps, 1)

    kept = {"shape": dict(hidden=args.hidden, side=SIDE), "front": FRONT, "log": []}
    for way in ("left", "right"):
        model = Side(args.hidden, SIDE)
        words, gaps, aims = stream(0, n, way)
        m = (n - 1 - args.span) // args.batch
        per = m // args.span  # the steps of one epoch
        total = max(int(args.epochs * per), 1)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: 1.0 - 0.9 * i / total)
        reset = args.reset if way == "right" else 0.0  # the half that reads backwards begins anew at every cut
        log("CELL209 the half that reads %s: %d weights (the net %d, its 108 numbers %d, the telling of a "
            "word %d); %d steps of %d rows of %d words, %.2f epochs, the rate %g falling to a tenth%s" % (
                READS[way], weights_of(model), weights_of(model.gru), weights_of(model.down), weights_of(model.word),
                total, args.batch, args.span, args.epochs, args.lr,
                "; a row begins anew with the chance %.2f" % reset if reset else ""))
        base = torch.arange(args.batch) * m
        h, seen, bits, first, said = None, 0, 0.0, 0.0, time.time()
        for step in range(total):
            s = (step % per) * args.span
            if s == 0:
                h = None
                shift = int(torch.randint(0, args.span, (1,)))  # every epoch cuts the rows at other places
            idx = base[:, None] + shift + s + torch.arange(args.span)[None, :]
            if h is not None and reset:
                h = h * (torch.rand(1, args.batch, 1) >= reset)
            pred, h = model(batch(words, gaps, idx), h)
            h = h.detach()
            short = torch.rand(args.batch, 1, 1) < 0.5  # these rows tell the word by the first numbers alone
            b, f, _ = cost(model, torch.where(short, pred * front, pred), aims[idx + 1])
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
        kept[way] = model.state_dict()
        kept["weights-" + way] = weights_of(model)
    torch.save(kept, args.out)
    log("CELL209 teach done: %s kept, %d weights in the two halves (a dictionary of counted vectors and of letters "
        "is outside them)" % (os.path.basename(args.out), kept["weights-left"] + kept["weights-right"]))


def cell_of(path):
    k = torch.load(path, weights_only=True, map_location="cpu")
    halves = {}
    for way in ("left", "right"):
        halves[way] = Side(**k["shape"])
        halves[way].load_state_dict(k[way])
        halves[way].eval()
    return halves, k


@torch.no_grad()
def read_left(model, feed, chunk=4096):
    """The left half reads all the words in their order: what it made after every word, [words, 108]."""
    out = np.zeros((len(feed), SIDE), dtype=np.float32)
    h = None
    for s in range(0, len(feed), chunk):
        got, h = model(torch.from_numpy(feed[s:s + chunk])[None], h)
        out[s:s + chunk] = got[0].numpy()
    return out


@torch.no_grad()
def read_right(model, feed, part, budget=1 << 16):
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
        x = torch.from_numpy(feed[np.where(on, idx, 0)] * on[..., None])
        packed = nn.utils.rnn.pack_padded_sequence(x, torch.from_numpy(lens), batch_first=True, enforce_sorted=True)
        y, _ = model.gru(packed)
        y = nn.utils.rnn.pad_packed_sequence(y, batch_first=True, total_length=longest)[0]
        got = torch.tanh(model.down(y)).numpy()
        out[idx[on]] = got[on]
        s += n
    return out


def states(args):
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    if os.path.exists(os.path.join(args.out, "done")):
        log("CELL209 %s is there" % args.out)
        return
    x, doc = enc208.text_of(args.text, args.bytes)
    n = len(x)
    halves, kept = cell_of(args.cell)
    points = point141.Points(x, doc)
    at, run = points.at[points.words], points.run[points.words]
    ends = points.ends
    which, table, _, _, share = forms_of(x, at, run, args.vectors)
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
    before = signs_of(x, at, since)
    nxt = np.concatenate([at[1:], [n]])
    stop = np.minimum(nxt, bounds[np.minimum(np.searchsorted(bounds, ends, side="left"), len(bounds) - 1)])
    after = signs_of(x, stop, ends)
    words = table[which]
    left = read_left(halves["left"], np.concatenate([words, before.astype(np.float32) / 16.0], 1))
    part = np.searchsorted(bounds, at, side="right") - 1  # the cut part a word begins in
    if args.kind == "one":
        right = np.zeros((len(at), SIDE), dtype=np.float32)
    else:
        right = read_right(halves["right"], np.concatenate([words, after.astype(np.float32) / 16.0], 1), part)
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
    tab[:, 2 * SIDE:] = signs_of(x, places, np.where(ok, ends[np.maximum(last, 0)], places)).astype(np.float32) / 16.0
    row = np.full(n, -1, dtype=np.int64)
    row[places] = np.arange(len(places))
    points.doc, points.row = doc, row
    points.fill(np.zeros(n, dtype=np.float64), row, tab)
    states144.save(args.out, points)
    log("CELL209 %s: %d bytes read by the cell of words %s (%d weights; %s), cut in %d parts; %d points, %d words, "
        "%d different as they are written; a word has a counted vector at %.1f %% of the places; %d states of %d "
        "numbers kept in %s" % (
            os.path.basename(args.text), n, os.path.basename(args.cell),
            kept["weights-left"] + (kept["weights-right"] if args.kind != "one" else 0),
            {"net": "both halves, 108 numbers of each", "one": "the left half only",
             "mix": "the first 52 numbers of each half beside the counted vector and the look of the word"}[args.kind],
            len(bounds) - 1, len(points.at), len(at),
            len(table), 100 * share, len(tab), tab.shape[1], args.out))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("teach")
    t.add_argument("--text", required=True, help="a text whose first 90 MB are those of enwik8")
    t.add_argument("--vectors", required=True, help="ids, vec of words counted in stage 201")
    t.add_argument("--out", required=True)
    t.add_argument("--bytes", type=int, default=0)
    t.add_argument("--hidden", type=int, default=256)
    t.add_argument("--batch", type=int, default=64, help="the rows of a step")
    t.add_argument("--span", type=int, default=64, help="the words of a row")
    t.add_argument("--epochs", type=float, default=2.0)
    t.add_argument("--lr", type=float, default=2e-3)
    t.add_argument("--reset", type=float, default=0.5,
                   help="the chance that a row of the half that reads backwards begins anew at a step")
    t.add_argument("--seed", type=int, default=209)
    t.set_defaults(fn=teach)
    s = sub.add_parser("states")
    s.add_argument("--cell", required=True)
    s.add_argument("--kind", choices=("net", "mix", "one"), required=True)
    s.add_argument("--vectors", required=True)
    s.add_argument("--text", required=True)
    s.add_argument("--probes", required=True,
                   help="where the answers of the text begin: the text is cut there and before their questions")
    s.add_argument("--out", required=True)
    s.add_argument("--bytes", type=int, default=0)
    s.set_defaults(fn=states)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
