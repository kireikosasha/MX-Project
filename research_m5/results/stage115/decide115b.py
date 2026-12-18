"""Stage 115: the rule of the dynamic evaluation, named in README before the runs of dyn115.sh.

choose: from the grid on the first half of valid (logs/dev/dyn-grid[-seed1].log), the rule and step with the lowest
        mean of the two seeds; prints "rule rate".
judge:  from the whole valid read with that step and without learning (logs/dev/dyn-full[-seed1].log), on the
        second half: taken if the mean of the two seeds is lower than without learning by 1 % or more.
"""
import sys


def lines(path):
    out = {}
    for line in open(path, errors="replace"):
        if line.startswith("DYN"):
            p = line.split()
            key = (p[3], float(p[5]))
            if p[6] == "first":
                out[key] = float(p[8])
            else:
                out[key] = (float(p[7]), float(p[10]), float(p[13]))
    return out


def choose():
    a, b = lines("logs/dev/dyn-grid.log"), lines("logs/dev/dyn-grid-seed1.log")
    both = sorted(set(a) & set(b))
    assert len(both) == 9, "the grid is not complete"
    mean = {k: (a[k] + b[k]) / 2 for k in both}
    best = min(both, key=lambda k: mean[k])
    for k in both:
        print("# %s %g: seed 0 %.4f, seed 1 %.4f, mean %.4f%s" % (k[0], k[1], a[k], b[k], mean[k],
                                                                    "  <- chosen" if k == best else ""), file=sys.stderr)
    print(best[0], "%g" % best[1])


def judge():
    a, b = lines("logs/dev/dyn-full.log"), lines("logs/dev/dyn-full-seed1.log")
    keys = sorted(a)
    still = [k for k in keys if k[1] == 0][0]
    moving = [k for k in keys if k[1] != 0][0]
    for k in (still, moving):
        print("%s %g: seed 0 all %.4f first %.4f second %.4f | seed 1 all %.4f first %.4f second %.4f" % (
            (k[0] if k[1] else "no learning"), k[1], *a[k], *b[k]))
    s0 = (a[still][2] + b[still][2]) / 2
    s1 = (a[moving][2] + b[moving][2]) / 2
    gain = (s0 - s1) / s0
    print("second half: without learning %.4f, with %.4f: %.2f %% fewer bits -> %s" % (
        s0, s1, 100 * gain, "take" if gain >= 0.01 else "leave"))


if __name__ == "__main__":
    {"choose": choose, "judge": judge}[sys.argv[1]]()
