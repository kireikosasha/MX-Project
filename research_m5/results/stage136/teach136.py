"""Stage 136: a cell taught on another text of 10^8 bytes by the unchanged program of stage 123 (with the foreign
memory) or of stage 116 (without it).  Two things of those programs are set from outside: the checksum the text is
checked against (that of the text given), and the bracket pairs -- those of a kept cell, so that every cell of the
stage has the same closers and one memory of the text serves them all.

    python teach136.py foreign --pairs-from A.keep --enwik8 PATH/ruwik8 ...   (then the options of rotate123.py)
    python teach136.py bytes   --pairs-from A.keep --enwik8 PATH/ruwik8 ...   (then the options of rotate116.py)
"""
import hashlib
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
kind = sys.argv[1]
assert kind in ("foreign", "bytes") and sys.argv[2] == "--pairs-from"
keep, rest = sys.argv[3], sys.argv[4:]
sys.path.insert(0, os.path.join(HERE, "..", "stage123" if kind == "foreign" else "stage116"))
if kind == "foreign":
    import rotate123 as program  # noqa: E402
else:
    import rotate116 as program  # noqa: E402

text = rest[rest.index("--enwik8") + 1]
program.SHA256 = hashlib.sha256(open(text, "rb").read()).hexdigest()
PAIRS = [tuple(p) for p in torch.load(keep, weights_only=True, map_location="cpu")["pairs"]]


def pairs_of_the_kept_cell(docs, log=None, **more):
    if log:
        log("text %s; the pairs of %s are used" % (os.path.basename(text), os.path.basename(keep)))
    return list(PAIRS)


program.lm.laws.find_stack = pairs_of_the_kept_cell
sys.argv = [program.__file__] + rest
program.main()
