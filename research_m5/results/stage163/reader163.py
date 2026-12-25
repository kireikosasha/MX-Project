"""Stage 163: stage155/reader155.py with one more key, --start AGAIN.pt: the second reader does not begin from
nothing but from a kept reader of the same form (a school of sentences from elsewhere first, questions of people
after it).  Without the key it is reader155.py.

    python reader163.py --start CROSS.pt --first HEAD.pt --counts C --school S --school-cache C --plain P
        --plain-cache C --dev D --dev-cache C --probes P --out AGAIN.pt [the keys of reader155.py]
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage155"))
import reader155 as M  # noqa: E402


def begin_from(start):
    """Every second reader made from now on begins from the kept one."""
    make = M.Q.Again

    def again(*a, **kw):
        net = make(*a, **kw)
        kept = torch.load(start, weights_only=True, map_location="cpu")
        assert dict(kept["shape"]) == dict(net.shape), "the kept reader is of another form"
        net.load_state_dict(kept["model"])
        print("READER163: the reader begins from %s (its epoch %d)" % (os.path.basename(start), kept["epoch"]),
              flush=True)
        return net

    M.Q.Again = again


def main():
    if "--start" in sys.argv:
        k = sys.argv.index("--start")
        begin_from(sys.argv[k + 1])
        del sys.argv[k:k + 2]
    M.main()


if __name__ == "__main__":
    main()
