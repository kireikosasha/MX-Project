"""Where the stack is wrong about a closing byte far from its opener.

The table of closing bytes in tally.py measures the distance to the opener on
top of the stack.  When a bracket stands inside a string, a character literal
or a comment, the stack keeps it, and every closing byte after it is measured
from it: the farthest rows of the table are then mostly such cases.  This
prints, for one corpus of the test run, how often the top of the stack is
right far from the opener and the line of each opener it is wrong about.

    python results/stage112/far.py py      (from research_m5/, after prep.py test)
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
import laws

PAIRS = {"py": "{} []", "c": "{} [] ()"}   # what laws.py found on the training text (see the logs)


def main():
    name = sys.argv[1]
    pairs = [(ord(p[0]), ord(p[1])) for p in PAIRS[name].split()]
    folder = os.path.join(HERE, "data", name)
    x = np.fromfile(os.path.join(folder, "test.bin"), dtype=np.uint8)
    ends = np.fromfile(os.path.join(folder, "test.idx"), dtype=np.int64)
    starts = np.zeros(len(x), dtype=bool)
    starts[0] = True
    starts[ends[:-1]] = True
    kind, _, since, _, _, _ = laws.run_stack(x, starts, pairs)
    closers = [b for _, b in pairs]
    where = np.flatnonzero((kind > 0) & np.isin(x, closers))
    right = kind[where] - 1 == np.array([closers.index(b) for b in x[where]])
    far = since[where]
    for low, high in ((256, 1024), (1024, None)):
        pick = (far > low) & (far <= high if high else True)
        print("%s, %d..%s bytes from the opener: %d closing bytes, the top of the stack right on %d" % (
            name, low + 1, high or "", pick.sum(), right[pick].sum()))
    seen = set()
    for t in where[(far > 256) & ~right]:
        opener = int(t - since[t])
        if opener in seen:
            continue
        seen.add(opener)
        text = x.tobytes()
        line = text[text.rfind(b"\n", 0, opener) + 1:text.find(b"\n", opener)]
        print("  opener at byte %d, wrong %d bytes later: %s" % (
            opener, since[t], line.decode("utf8", "replace").strip()[:100]))


if __name__ == "__main__":
    main()
