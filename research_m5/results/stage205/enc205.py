"""Stage 205: the states of another frozen net in the place of the states of the cell.

The reader of the device (span177.py) takes of a text the states of the cell before and after every word, kept in a
folder by states144.py.  This program keeps the same folder with the states of a small BERT that nobody taught to
answer (Turc et al., 2019: the pre-trained weights as they are): a place of the text gets what the net made of the
last piece of a word that ends before the place.  A BERT reads both ways, the cell reads from left to right, so the
text is cut where the cell is asked: at every place where an answer begins (the probes) and where the line of that
answer -- its question -- begins.  A cut part is read with the parts before it as its left side and with nothing
after it.  So a page is read without the questions under it (as a library that is read once), a question is read
after its page, and no word sees the answer that stands after its question.

    python -I enc205.py states --model DIR --text TEXT --probes PROBES --out FOLDER [--layers last] [--bytes N]

--layers both keeps the two last layers side by side (twice as wide); --bytes N reads only the first N bytes of the
test part of the text (a check).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from transformers import BertConfig, BertModel, BertTokenizerFast

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.environ.get("MX_RESULTS") or os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(R, "stage144"))
import states144  # noqa: E402  (it puts the stages of the cell on the path)

point141 = states144.point141
T0 = time.time()
WINDOW, STEP = 384, 256  # the pieces of words a reading holds; how many of them, the last ones, it is kept for


def log(s):
    print("%s (%.0f s)" % (s, time.time() - T0), flush=True)


def net_of(folder):
    """The pre-trained net of the folder, as it is."""
    model = BertModel(BertConfig.from_json_file(os.path.join(folder, "config.json")), add_pooling_layer=False)
    safe = os.path.join(folder, "model.safetensors")
    if os.path.exists(safe):
        from safetensors.torch import load_file
        kept = load_file(safe)
    else:
        kept = torch.load(os.path.join(folder, "pytorch_model.bin"), map_location="cpu", weights_only=True)
    old = (("LayerNorm.gamma", "LayerNorm.weight"), ("LayerNorm.beta", "LayerNorm.bias"))
    kept = {k[len("bert."):].replace(*old[0]).replace(*old[1]): v for k, v in kept.items() if k.startswith("bert.")}
    own = model.state_dict()
    take = {k: v for k, v in kept.items() if k in own and own[k].shape == v.shape}
    new = sorted(k for k in own if k not in take and not k.endswith(("position_ids", "token_type_ids")))
    assert not new, new
    model.load_state_dict(take, strict=False)
    return model.eval()


def cuts_of(x, probes):
    """Where the text is cut: where an answer begins and where its line (the question) begins."""
    raw = x.tobytes()
    cuts = set()
    with open(probes) as fh:
        for line in fh:
            at = int(json.loads(line)["at"])
            if 0 < at < len(raw):
                cuts.add(at)
                cuts.add(raw.rfind(b"\n", 0, at) + 1)
    return np.array(sorted(c for c in cuts if c > 0), dtype=np.int64)


def text_of(path, limit=0):
    """The bytes and the pages of the test part of a text, as states144.py takes them."""
    import cache114 as cache
    data = open(path, "rb").read()
    _, _, (lo, hi) = cache.layout(data, "standard")
    if limit:
        hi = min(hi, lo + limit)
    text = cache.Text(data[lo:hi])
    return np.asarray(text.x), np.asarray(text.doc)


def pieces_of(tok, x, cuts, batch=4096):
    """The pieces of words of the text cut at the places `cuts`: their numbers in the dictionary, the place after
    each of them in the bytes of the text, and where the cut parts end among the pieces."""
    raw = x.tobytes()
    bounds = np.unique(np.concatenate([[0], cuts, [len(raw)]]))
    ids, ends, stops = [], [], []
    for s in range(0, len(bounds) - 1, batch):
        part = bounds[s:s + batch + 1]
        texts, offs = [], []
        for a, b in zip(part[:-1], part[1:]):
            t = raw[a:b].decode("utf-8", errors="surrogateescape")
            if any(0xDC80 <= ord(c) <= 0xDCFF for c in t):  # a byte that is no letter: one sign for one byte
                t = "".join("?" if 0xDC80 <= ord(c) <= 0xDCFF else c for c in t)
            cp = np.frombuffer(t.encode("utf-32-le"), dtype=np.uint32)
            width = 1 + (cp >= 0x80) + (cp >= 0x800) + (cp >= 0x10000)
            off = np.concatenate([[0], np.cumsum(width)])
            assert off[-1] == b - a, (a, b, off[-1])
            texts.append(t)
            offs.append(off + a)
        enc = tok(texts, add_special_tokens=False, return_offsets_mapping=True, return_attention_mask=False,
                  return_token_type_ids=False, verbose=False)
        for i, off in enumerate(offs):
            got = enc["input_ids"][i]
            ids.extend(got)
            ends.extend(off[[e for _, e in enc["offset_mapping"][i]]].tolist() if got else [])
            stops.append(len(ids))
    ids, ends = np.array(ids, dtype=np.int64), np.array(ends, dtype=np.int64)
    assert (np.diff(ends) >= 0).all(), "the pieces do not stand in the order of the text"
    return ids, ends, np.array(stops, dtype=np.int64)


def chunks_of(stops, window=WINDOW, step=STEP):
    """What is read at once.  A cut part of the text ends at stops[i]; it is read from its end backwards in chunks of
    at most `step` pieces, a chunk [lo, hi) in a reading [from, hi) of at most `window` pieces: nothing after hi."""
    out, begin = [], 0
    for end in stops:
        hi = int(end)
        while hi > begin:
            lo = max(begin, hi - step)
            out.append((max(0, hi - window), lo, hi))
            hi = lo
        begin = int(end)
    return out


@torch.no_grad()
def read(model, tok, ids, chunks, layers, budget=24000):
    """What the net makes of every piece: [the pieces, H]."""
    width = model.config.hidden_size * (2 if layers == "both" else 1)
    vec = np.zeros((len(ids), width), dtype=np.float16)
    order = sorted(range(len(chunks)), key=lambda i: chunks[i][2] - chunks[i][0])
    cls, sep, pad = tok.cls_token_id, tok.sep_token_id, tok.pad_token_id
    s, done, said = 0, 0, time.time()
    while s < len(order):
        longest = chunks[order[s]][2] - chunks[order[s]][0]
        n = 1
        while s + n < len(order) and (n + 1) * (chunks[order[s + n]][2] - chunks[order[s + n]][0] + 2) <= budget:
            n += 1
        group = [chunks[i] for i in order[s:s + n]]
        longest = max(hi - start for start, _, hi in group)
        inp = torch.full((n, longest + 2), pad, dtype=torch.long)
        mask = torch.zeros((n, longest + 2), dtype=torch.long)
        for b, (start, lo, hi) in enumerate(group):
            k = hi - start
            inp[b, 0], inp[b, k + 1] = cls, sep
            inp[b, 1:k + 1] = torch.from_numpy(ids[start:hi])
            mask[b, :k + 2] = 1
        out = model(input_ids=inp, attention_mask=mask, output_hidden_states=(layers == "both"))
        got = torch.cat(out.hidden_states[-2:], -1) if layers == "both" else out.last_hidden_state
        for b, (start, lo, hi) in enumerate(group):
            vec[lo:hi] = got[b, 1 + lo - start:1 + hi - start].numpy().astype(np.float16)
            done += hi - lo
        s += n
        if time.time() - said > 60:
            said = time.time()
            log("  %d of %d pieces" % (done, len(ids)))
    assert done == len(ids), (done, len(ids))
    return vec


def states(args):
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    if os.path.exists(os.path.join(args.out, "done")):
        log("ENC205 %s is there" % args.out)
        return
    x, doc = text_of(args.text, args.bytes)
    cuts = cuts_of(x, args.probes)
    tok = BertTokenizerFast.from_pretrained(args.model, do_lower_case=True)
    tok.model_max_length = 10 ** 9
    model = net_of(args.model)
    ids, ends, stops = pieces_of(tok, x, cuts)
    chunks = chunks_of(stops)
    log("%s: %d bytes, %d pieces of words in %d parts (cut before %d questions and answers), %d readings of %d "
        "pieces at most" % (os.path.basename(args.text), len(x), len(ids), len(stops), len(cuts), len(chunks),
                            WINDOW))
    vec = read(model, tok, ids, chunks, args.layers)
    points = point141.Points(x, doc)
    places = points.places()
    last = np.searchsorted(ends, places, side="right") - 1  # the last piece that ends at the place or before it
    table = np.where(last[:, None] >= 0, vec[np.maximum(last, 0)], 0).astype(np.float16)
    row = np.full(len(x), -1, dtype=np.int64)
    row[places] = np.arange(len(places))
    points.doc, points.row = doc, row
    points.fill(np.zeros(len(x), dtype=np.float64), row, table)
    states144.save(args.out, points)
    words = len(points.words)
    log("ENC205 %s: %d bytes read by %s (%d weights, nothing taught), %d pieces of words (%.2f a word), %d points, "
        "%d words, %d states of %d numbers kept in %s" % (
            os.path.basename(args.text), len(x), os.path.basename(args.model.rstrip("/")),
            sum(p.numel() for p in model.parameters()), len(ids), len(ids) / max(words, 1), len(points.at), words,
            len(table), table.shape[1], args.out))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("states")
    s.add_argument("--model", required=True, help="the folder of the pre-trained net")
    s.add_argument("--text", required=True)
    s.add_argument("--probes", required=True,
                   help="where the answers of the text begin: the text is cut there and before their questions")
    s.add_argument("--out", required=True)
    s.add_argument("--layers", choices=("last", "both"), default="last")
    s.add_argument("--bytes", type=int, default=0)
    s.set_defaults(fn=states)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
