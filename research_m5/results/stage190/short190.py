"""Stage 190: a short reading.  The programs that prepare a text for the cell and run the cell over it (tables153.py,
prepare139.py, states144.py) take the test part of a text to be its bytes 95..100 MB, whatever stands there: for a
few pages of one's own nearly all of it is filling, and the cell reads 5 MB to answer a question on a kilobyte.
This launcher runs such a program unchanged with the parts of a text laid out short:

    the valid part   90 MB .. 90 MB + 65536 bytes   (nothing of it is used; it only must not be empty)
    the test part    95 MB .. 95 MB + MX_SHORT bytes

and with the cell reading the test part as one stream.  The programs cut a part into 16 streams, each begun 2048
bytes early from an empty state; a part of 5 MB keeps its first 312 500 bytes in the first stream, so pages that
stand in the first 312 500 bytes are read here as there: from the start of the part, in one go.  What the cell is
given at a byte looks only back, so cutting the part after the pages changes nothing before the cut (same190.py
compares the kept states of the two readings).

With MX_TOPS the commonest followers of the memory of enwik8 (prepare139.py counts them in a pass over the whole
memory, 11.8 GB, at every text, however short) are counted once and kept in that folder, under the name, the size
and the date of the file of the memory.  A memory counted in the process (the tables of the library) is not kept.

    MX_SHORT=N [MX_TOPS=FOLDER] python short190.py PROGRAM.py ARGUMENTS...
"""
import hashlib
import os
import runpy
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for stage in ("stage141", "stage114"):
    sys.path.insert(0, os.path.join(HERE, "..", stage))
import cache114  # noqa: E402
import point141  # noqa: E402
import second114  # noqa: E402
import tops114  # noqa: E402

MB = 10 ** 6
VALID = 65536
FIRST = 312500  # the first stream of a part of 5 MB cut into 16
SHORT = int(os.environ["MX_SHORT"])
TOPS = os.environ.get("MX_TOPS", "")
assert 0 < SHORT <= FIRST, "the short part is at most the first stream of the long one: %d bytes" % FIRST


def layout(data, test="standard", small=0.0):
    assert test == "standard" and not small and len(data) == 100 * MB
    return 90 * MB, (90 * MB, 90 * MB + VALID), (95 * MB, 95 * MB + SHORT)


def run_cell(model, lesson, places, hidden):
    return RUN(model, lesson, places, hidden, streams=1)


def name_of(mem):
    """Where the followers of a memory read from files are kept (None: nowhere)."""
    path = getattr(mem.pair, "filename", None)
    if not TOPS or path is None:
        return None
    path = os.path.realpath(str(path))
    st = os.stat(path)
    key = "%s %d %d %d %d" % (path, st.st_size, st.st_mtime_ns, len(mem.pair), len(mem.context))
    return os.path.join(TOPS, hashlib.sha256(key.encode()).hexdigest()[:20])


def tops2_of(mem):
    """second114.tops2_of; for a memory read from files the answer is kept on the disk."""
    path = name_of(mem)
    if path is None:
        return TOPS2(mem)
    if not os.path.exists(path + ".done"):
        os.makedirs(TOPS, exist_ok=True)
        top1, top2 = TOPS2(mem)
        for name, a in (("top1", top1), ("top2", top2)):
            np.save(path + ".%s.new.npy" % name, a)
            os.replace(path + ".%s.new.npy" % name, path + ".%s.npy" % name)
        with open(path + ".done", "w") as fh:
            fh.write("%d contexts\n" % len(top1))
    top1, top2 = (np.load(path + ".%s.npy" % name, mmap_mode="r") for name in ("top1", "top2"))
    assert len(top1) == len(top2) == len(mem.context)
    return top1, top2


def tops_of(mem):
    """tops114.tops_of: the first of the two followers second114.tops2_of gives (the same lines count it)."""
    if name_of(mem) is None:
        return TOPS1(mem)
    return tops2_of(mem)[0]


RUN, TOPS1, TOPS2 = point141.run_cell, tops114.tops_of, second114.tops2_of
cache114.layout = layout
point141.run_cell = run_cell
tops114.tops_of = tops_of
second114.tops2_of = tops2_of

if __name__ == "__main__":
    program = os.path.abspath(sys.argv[1])
    sys.argv = [program] + sys.argv[2:]
    sys.path.insert(0, os.path.dirname(program))
    runpy.run_path(program, run_name="__main__")
