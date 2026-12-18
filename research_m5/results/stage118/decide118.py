"""Stage 118: the rule named in README before dev118.sh.

The experts are taken if the mean valid of the two seeds of `moe` (eight experts, one working on each byte) is at
least 0.3 % below that of `ffn` (one expert always working: the same reading per byte, an eighth of the weights) and
at least 0.3 % below the cell of stage 116 without the block (`bytes`).  Also printed: `ffn` against `bytes`, what
the block is worth for its reading.
"""
import os


def valid(path):
    if not os.path.exists(path):
        return None
    for line in open(path, errors="replace"):
        if line.startswith("RESULT"):
            return float(line.split(" valid ")[1].split()[0])
    return None


def arm(folder, name):
    return [valid("%s/enwik8__dev-dm-256-e11-%s%s.log" % (folder, name, t)) for t in ("", "-seed1")]


def mean(v):
    return None if None in v else sum(v) / len(v)


def main():
    arms = {"bytes (stage 116)": arm("../stage116/logs/dev", "bytes"), "ffn": arm("logs/dev", "ffn"),
            "moe": arm("logs/dev", "moe")}
    for name, v in arms.items():
        m = mean(v)
        print("%-20s seed 0 %s  seed 1 %s  mean %s" % (name, *("-" if x is None else "%.4f" % x for x in v + [m])))
    base, ffn, moe = (mean(v) for v in arms.values())
    if None in (base, ffn, moe):
        print("not decided: an arm is missing")
        return
    print("ffn against bytes: %+.2f %%" % (100 * (ffn / base - 1)))
    print("moe against ffn: %+.2f %%" % (100 * (moe / ffn - 1)))
    print("moe against bytes: %+.2f %%" % (100 * (moe / base - 1)))
    print("cell: %s" % ("moe" if moe <= 0.997 * ffn and moe <= 0.997 * base else "bytes"))


if __name__ == "__main__":
    main()
