"""Stage 120: the rule named in README before dev120.sh.

`deep` (a third LSTM with its own weights) and `twice` (the second LSTM read twice over each byte) are each taken if
the mean valid of their two seeds is at least 0.3 % below that of the cell of stage 116 (`bytes`).  If both are
taken, `twice` is the cell unless it is more than 0.3 % above `deep`: the same reading for 592 128 fewer weights.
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
    arms = {"bytes (stage 116)": arm("../stage116/logs/dev", "bytes"), "deep": arm("logs/dev", "deep"),
            "twice": arm("logs/dev", "twice")}
    for name, v in arms.items():
        m = mean(v)
        print("%-20s seed 0 %s  seed 1 %s  mean %s" % (name, *("-" if x is None else "%.4f" % x for x in v + [m])))
    base, deep, twice = (mean(v) for v in arms.values())
    if None in (base, deep, twice):
        print("not decided: an arm is missing")
        return
    print("deep against bytes: %+.2f %%" % (100 * (deep / base - 1)))
    print("twice against bytes: %+.2f %%" % (100 * (twice / base - 1)))
    print("twice against deep: %+.2f %%" % (100 * (twice / deep - 1)))
    take_deep, take_twice = deep <= 0.997 * base, twice <= 0.997 * base
    if take_deep and take_twice:
        cell = "twice" if twice <= 1.003 * deep else "deep"
    else:
        cell = "deep" if take_deep else "twice" if take_twice else "bytes"
    print("cell: %s" % cell)


if __name__ == "__main__":
    main()
