"""Stage 116: the rule named in README before dev116.sh.

The slow reader of words is taken (it becomes the cell of the next long run) if the mean valid of its two seeds is
at least 0.3 % below that of the wider byte LSTM with the same weights (the same rule as for attention in stage 115,
against an equal spend of weights).  Also printed: both against the cell without a second level (stage 115,
dev115k.sh), and the words against the same LSTM at every byte: within 0.3 % means the word rate keeps what the second
layer gives with about one step in six.
"""
import os


def valid(path):
    if not os.path.exists(path):
        return None
    for line in open(path, errors="replace"):
        if line.startswith("RESULT"):
            return float(line.split(" valid ")[1].split()[0])
    return None


def arm(folder, h, name):
    return [valid("%s/enwik8__dev-dm-%d-e11-%s%s.log" % (folder, h, name, t)) for t in ("", "-seed1")]


def mean(v):
    return None if None in v else sum(v) / len(v)


def main():
    arms = {"second (stage 115)": arm("../stage115/logs/dev", 256, "second"), "words": arm("logs/dev", 256, "words"),
            "bytes": arm("logs/dev", 256, "bytes"), "wide": arm("logs/dev", 400, "wide")}
    for name, v in arms.items():
        m = mean(v)
        print("%-20s seed 0 %s  seed 1 %s  mean %s" % (name, *("-" if x is None else "%.4f" % x for x in v + [m])))
    base, words, bytes_, wide = (mean(v) for v in arms.values())
    if words is None or wide is None:
        print("not decided: the words or the wide cell is missing")
        return
    for name, m in (("wide", wide), ("bytes", bytes_)):
        if m is not None:
            print("words against %s: %+.2f %%" % (name, 100 * (words / m - 1)))
    for name, m in (("words", words), ("wide", wide), ("bytes", bytes_)):
        if m is not None:
            print("%s against the cell of stage 115: %+.2f %%" % (name, 100 * (m / base - 1)))
    if bytes_ is not None:
        print("the rate of words %s what the second layer at every byte gives" % (
            "keeps" if words <= 1.003 * bytes_ else "does not keep"))
    print("cell: %s" % ("words" if words <= 0.997 * wide else "second"))


if __name__ == "__main__":
    main()
