"""Stage 145, a reference: GPT-2 on the same pages of real questions.  For every answer of the dev and test halves of
text145.py GPT-2 gets the text of the page up to the answer -- the paragraph, the questions before with their answers,
the question -- with the XML entities turned back into their characters, and what it gives to the answer is kept:
the sum and the least of the log-probabilities of its tokens, whether every token is the likeliest one.  Nothing is
taught.  The reading itself is that of stage 139 (gpt139.read, unchanged).

    python3 -I gpt145.py --model PATH/gpt2          (reads data/school8 and data/school-probes.jsonl)
"""
import argparse
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage139"))
import gpt139  # noqa: E402
from gpt139 import OPEN, log, plain  # noqa: E402

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

VALID = (90 * 10 ** 6, 91 * 10 ** 6)


def questions(data):
    with open(os.path.join(data, "school8"), "rb") as fh:
        fh.seek(VALID[0])
        text = fh.read(VALID[1] - VALID[0])
    out = []
    with open(os.path.join(data, "school-probes.jsonl")) as fh:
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="the folder with the files of GPT-2")
    ap.add_argument("--data", default=os.path.join(HERE, "data"))
    ap.add_argument("--budget", type=int, default=12000, help="tokens in a batch, padding counted")
    ap.add_argument("--first", type=int, default=0, help="a quick check: only the first N answers")
    ap.add_argument("--show", type=int, default=0, help="print the first N answers one by one")
    ap.add_argument("--out", help="where the lines go (default: data/gpt145-MODEL.jsonl)")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model)
    model.eval()
    name = os.path.basename(args.model.rstrip("/"))
    log("GPT145 %s, %d weights, up to %d tokens" % (name, sum(p.numel() for p in model.parameters()),
                                                    model.config.n_positions))
    items = questions(args.data)
    if args.first:
        items = items[:args.first]
    got = gpt139.read(model, tok, items, args.budget, model.config.n_positions)
    with open(args.out or os.path.join(args.data, "gpt145-%s.jsonl" % name), "w") as fh:
        for (p, _, _), g in zip(items, got):
            fh.write(json.dumps(dict(uuid=p["uuid"], part=p["part"], nth=p["nth"], **g)) + "\n")
    for part in ("dev", "test"):
        rows = [g for (p, _, _), g in zip(items, got) if p["part"] == part]
        if rows:
            sums = sorted(g["sum"] for g in rows)
            print("%s half, %d answers of %.2f tokens on average (%d pages cut at the start to fit): the answer costs "
                  "%.2f bits, the whole answer more than a half %.1f %%, every token more than a half %.1f %%, every "
                  "token the likeliest %.1f %%" % (
                      part, len(rows), sum(g["tokens"] for g in rows) / len(rows), sum(g["cut"] for g in rows),
                      -sum(sums) / len(sums) / math.log(2), 100.0 * sum(s > math.log(0.5) for s in sums) / len(sums),
                      100.0 * sum(g["least"] > math.log(0.5) for g in rows) / len(rows),
                      100.0 * sum(g["greedy"] for g in rows) / len(rows)))
    for (p, before, answer), g in list(zip(items, got))[:args.show]:
        print("   %-4s %r -> %r: whole %.3f, the least token %.3f, %s" % (
            p["part"], before[-70:], answer, math.exp(g["sum"]), math.exp(g["least"]), "greedy" if g["greedy"] else "-"))
    log("GPT145 %s done" % name)


if __name__ == "__main__":
    main()
