"""Stage 151, a check before the run: the tables of the library counted for several texts at once (build151.py)
answer the contexts of one of the texts as the tables counted for that text alone (stage134/build134.py) do: the same
keys with the same counts, and the same numbers of every context.

    python check151.py --text data-small/school8-2 --together data-small/tables/size-00960 \
        --alone data-small/tables-alone/size-00960 --orders 8
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage134"))
import build134  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True, help="the text the tables --alone were counted for")
    ap.add_argument("--together", required=True)
    ap.add_argument("--alone", required=True)
    ap.add_argument("--orders", type=int, nargs="+", required=True)
    args = ap.parse_args()
    with open(args.text, "rb") as fh:
        data = fh.read()
    get = lambda folder, k, what: np.load(os.path.join(folder, "order-%d.%s.npy" % (k, what)))
    for k in args.orders:
        asked = build134.asked_contexts(data, k)
        pair = get(args.together, k, "pair")
        mine = np.isin(pair >> build134.U8, asked)
        assert np.array_equal(pair[mine], get(args.alone, k, "pair")), "order %d: the keys differ" % k
        assert np.array_equal(get(args.together, k, "count")[mine], get(args.alone, k, "count")), "order %d: the counts differ" % k
        context = get(args.together, k, "context")
        one = np.isin(context, asked)
        assert np.array_equal(context[one], get(args.alone, k, "context"))
        for what in ("total", "distinct", "most", "top1", "top2"):
            assert np.array_equal(get(args.together, k, what)[one], get(args.alone, k, what)), "order %d: %s differs" % (k, what)
        print("order %d: %d keys of %d contexts counted together, %d keys of %d contexts are asked by %s: the same keys, "
              "counts and numbers of a context as counted alone" % (
                  k, len(pair), len(context), int(mine.sum()), int(one.sum()), os.path.basename(args.text)))


if __name__ == "__main__":
    main()
