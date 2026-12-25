"""Stage 165: the reference in a school where the place of a question says nothing.  GPT-2 small is taught by the
teaching of stage 162 (tune162.teach, step for step: the same aim, rate, batches and seed) on a school text whose
questions stand in a random order on every page (shuf8 of stage 164), and the epoch is kept by the dev half of the
questions that stand alone on their pages (alone8 of stage 162) -- the layout the reference is asked to read -- not
by the dev half in the layout of the school.  Then it reads what the reference of stage 162 read, by the same
reading (tune162.items_of, tune153.read).

    python tune165.py --model gpt2 --school shuf8 --dev alone8 alone-probes.jsonl taught --save gpt165.pt --out DIR \\
        --read alone alone8 alone-probes.jsonl taught any \\
        --read school school8 school-probes.jsonl valid any

--dev TEXT PROBES WHERE: the answers with part dev of that text choose the epoch.  --read as in tune162.py.  The
lines go to DIR/gpt165.NAME.jsonl.  With --save, when the file is there, nothing is taught: the kept weights read.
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2", help="a name the hub knows or a folder with the files of GPT-2")
    ap.add_argument("--school", required=True, help="the school text whose taught part is taught")
    ap.add_argument("--dev", nargs=3, required=True, metavar=("TEXT", "PROBES", "WHERE"),
                    help="the answers with part dev of this text choose the epoch")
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
    for name, text, probes, where, conds in args.read + [["dev"] + args.dev + ["any"]]:
        assert where in M.PLACES and os.path.exists(text) and os.path.exists(probes), (name, text, probes, where)
    assert os.path.exists(args.school), args.school
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model).to(device)
    limit = model.config.n_positions
    if os.path.exists(args.save):
        model.load_state_dict(torch.load(args.save, map_location=device, weights_only=True))
        model.eval()
        T.log("TUNE165: the kept weights %s read, nothing is taught" % os.path.basename(args.save))
    else:
        texts = T.pages([args.school])
        if args.pages:
            texts = texts[:args.pages]
        dev = [it for it in M.items_of(args.dev[0], args.dev[1], args.dev[2], "any") if it[0]["part"] == "dev"]
        assert dev, "no answers with part dev in %s" % args.dev[1]
        if args.first:
            dev = dev[:args.first]
        T.log("TUNE165: the school is %s; the epoch is kept by %d answers of the dev half of %s" % (
            os.path.basename(args.school), len(dev), os.path.basename(args.dev[0])))
        M.teach(model, tok, texts, dev, args, device, limit)
        torch.save(model.state_dict(), args.save + ".new")
        os.replace(args.save + ".new", args.save)
    os.makedirs(args.out, exist_ok=True)
    for name, text, probes, where, conds in args.read:
        out = os.path.join(args.out, "gpt165.%s.jsonl" % name)
        if os.path.exists(out):
            T.log("%s: read before" % name)
            continue
        items = M.items_of(text, probes, where, conds)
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
    T.log("TUNE165 done")


if __name__ == "__main__":
    main()
