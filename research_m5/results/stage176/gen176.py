"""Stage 176: the reference gives its answers by itself.  GPT-2 small taught in the school where the place of a
question says nothing (stage 165, the kept weights) reads a page up to the place where the answer begins, exactly as
tune153.read gives it the page, and then writes on: at every step the likeliest token, until a line ends or --most
tokens are written.  What it wrote before the end of the line is its answer.  No token of the right answer is given
to it -- the measure of stage 175 (span175.py), where the device gives a run of words by itself.

    python gen176.py --model GPT2 --weights gpt165.pt --out DIR --read NAME TEXT PROBES [--read ...] [--part test]

The lines go to DIR/gpt176.NAME.jsonl: the answer, how many tokens were written, whether the line ended, whether
the page was cut at its start.
"""
import argparse
import json
import os
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage162"))
import tune162 as M  # noqa: E402  (it puts stage 153 on the path)

T = M.T


@torch.no_grad()
def write(model, tok, before, most, limit, device):
    """The text the model writes after `before`, up to the end of a line: the answer, the tokens written, whether
    the line ended, whether the page was cut."""
    b = tok.encode(before)
    cut = max(0, len(b) - (limit - 1 - most))
    ids = torch.tensor([[tok.bos_token_id] + b[cut:]], device=device)
    out = model(input_ids=ids, use_cache=True)
    past, nxt, said = out.past_key_values, int(out.logits[0, -1].argmax()), []
    while True:
        said.append(nxt)
        text = tok.decode(said)
        if "\n" in text or len(said) >= most:
            break
        out = model(input_ids=torch.tensor([[nxt]], device=device), past_key_values=past, use_cache=True)
        past, nxt = out.past_key_values, int(out.logits[0, -1].argmax())
    return text.split("\n")[0].strip(), len(said), "\n" in text, cut > 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="the folder with the files of GPT-2")
    ap.add_argument("--weights", required=True, help="the kept weights of the reference (stage 165)")
    ap.add_argument("--out", required=True, help="the folder the lines of the answers go to")
    ap.add_argument("--read", nargs=3, action="append", required=True, metavar=("NAME", "TEXT", "PROBES"))
    ap.add_argument("--part", help="only the answers of this half")
    ap.add_argument("--most", type=int, default=40, help="the tokens written at most")
    ap.add_argument("--first", type=int, default=0, help="a quick check: only the first N answers of a text")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model).to(device)
    model.load_state_dict(torch.load(args.weights, map_location=device, weights_only=True))
    model.eval()
    limit = model.config.n_positions
    T.log("GEN176: the kept weights %s write the answers, %d tokens at most" % (os.path.basename(args.weights), args.most))
    os.makedirs(args.out, exist_ok=True)
    for name, text, probes in args.read:
        out = os.path.join(args.out, "gpt176.%s.jsonl" % name)
        if os.path.exists(out):
            T.log("%s: written before" % name)
            continue
        items = [it for it in M.items_of(text, probes, "taught", "any") if not args.part or it[0]["part"] == args.part]
        if args.first:
            items = items[:args.first]
        rows = []
        for n, (p, before, _) in enumerate(items):
            said, many, ended, cut = write(model, tok, before, args.most, limit, device)
            rows.append(dict(uuid=p["uuid"], cond=p["cond"], part=p["part"], answer=said, tokens=many, ended=ended, cut=cut))
            if (n + 1) % 200 == 0:
                T.log("  %s: %d of %d answers" % (name, n + 1, len(items)))
        with open(out + ".new", "w") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        os.replace(out + ".new", out)
        T.log("%s: %d answers written; the line ended at %.1f %% of them, %.1f tokens an answer, %d pages cut: %s" % (
            name, len(rows), 100.0 * sum(r["ended"] for r in rows) / max(len(rows), 1),
            sum(r["tokens"] for r in rows) / max(len(rows), 1), sum(r["cut"] for r in rows), out))
    T.log("GEN176 done")


if __name__ == "__main__":
    main()
