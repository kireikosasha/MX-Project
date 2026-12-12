"""Stage 111, the table: the stories are told in words. Of every task, the share of right last answers on the three
tests (all the short stories, 60 of 100 words, 60 of 500) of the cell and of the rivals, and how often each is wrong
when sure.

    python tally.py logs/ladder [logs/formal ...]

The cell is 'sure' of an answer when it does not depend on the words it does not know and every transition on the way
was taught; a rival, when it gives the answer with a probability of at least 0.99. The three lines of the cell differ
in the guess where it is not sure (marks.py): 'dm-weighed' is the cell as named before the test, 'dm-spare' and
'dm-most' are printed for comparison. Of a family of rivals the size with the higher mean of the three tests is shown.
"""
import collections, glob, os, re, sys

CELLS = ("dm-weighed", "dm-spare", "dm-most")
CELL = CELLS[0]
FAMS = ("lstm", "stack", "transformer")
TESTS = ("short", "100", "500")


def read(folder):
    rows = collections.OrderedDict()
    for f in sorted(glob.glob(os.path.join(folder, "*.log"))):
        for line in open(f):
            if line.startswith("RESULT"):
                p = line.split()
                head = line.split("|")[0].split()
                tests = [float(x) for x in re.findall(r"\| \S+ ([\d.]+)", line)]
                sure = [tuple(int(v) for v in t) for t in re.findall(r"sure (\d+) wrong (\d+) of (\d+)", line)]
                conf = [tuple(int(v) for v in t) for t in re.findall(r"sure99 (\d+) wrong (\d+)", line)]
                rows.setdefault(p[1], collections.OrderedDict())[p[2]] = (tests, sure, conf, dict(zip(head[3::2], head[4::2])))
    return rows


def main():
    every = collections.OrderedDict()
    for folder in sys.argv[1:]:
        rows = read(folder)
        every.update((folder + "/" + k, v) for k, v in rows.items())
        print(f"\n{folder}: {len(rows)} tasks (short / 100 / 500 words, % of last answers right)")
        for name, kinds in rows.items():
            cells = []
            for kind, (tests, sure, conf, extra) in kinds.items():
                text = "/".join(f"{t:.0f}" if t == int(t) else f"{t:.1f}" for t in tests)
                if kind == CELL:
                    text += (f" [{extra.get('bank')}, {extra.get('marks')} marks, {extra.get('known')} of {extra.get('met')} words known, {extra.get('strangers')} with a foreign mark, "
                             f"sure {'/'.join(f'{100 * a / max(1, c):.0f}' for a, _, c in sure)} %" + (", SURE AND WRONG " + "/".join(str(b) for _, b, _ in sure) if any(b for _, b, _ in sure) else "") + "]")
                cells.append(f"{kind} {text}")
            print(f"  {name}: " + "; ".join(cells))
    names = list(every)
    if not names:
        return
    print(f"\nall {len(names)} tasks, the mean share of right last answers (short / 100 / 500 words; a task with no result counts as zero):")
    means = {}
    for kind in list(CELLS) + [f"{fam}-{w}" for fam in FAMS for w in (48, 128)]:
        got = [every[n][kind][0] for n in names if kind in every[n] and len(every[n][kind][0]) == 3]
        if got:
            means[kind] = [sum(t[i] for t in got) / len(names) for i in range(3)]
            print(f"  {kind}: " + " / ".join(f"{v:.1f}" for v in means[kind]) + f"   ({len(got)} tasks)")
    best = {fam: max((means.get(f"{fam}-{w}", [0, 0, 0]) for w in (48, 128)), key=sum) for fam in FAMS}
    for fam in FAMS:
        print(f"  best {fam}: " + " / ".join(f"{v:.1f}" for v in best[fam]) + f"   (the mean of the three {sum(best[fam]) / 3:.1f})")
    if CELL in means:
        top = max(best.values(), key=sum)
        print(f"  the cell: the mean of the three {sum(means[CELL]) / 3:.1f}; ahead of the best rival by {(sum(means[CELL]) - sum(top)) / 3:+.1f} "
              "(by tests: " + " / ".join(f"{means[CELL][i] - top[i]:+.1f}" for i in range(3)) + ")")
    exact = {kind: sum(1 for n in names if kind in every[n] and every[n][kind][0] and all(t == 100.0 for t in every[n][kind][0])) for kind in CELLS}
    for fam in FAMS:
        exact[fam] = sum(1 for n in names if any(f"{fam}-{w}" in every[n] and all(t == 100.0 for t in every[n][f"{fam}-{w}"][0]) for w in (48, 128)))
    print("exact (100 % on the three tests): " + ", ".join(f"{k} {v}" for k, v in exact.items()))
    per = [[0, 0, 0] for _ in range(3)]
    known = met = strangers = 0
    for n in names:
        if CELL in every[n]:
            for i, (a, b, c) in enumerate(every[n][CELL][1]):
                per[i][0] += a
                per[i][1] += b
                per[i][2] += c
            extra = every[n][CELL][3]
            known, met, strangers = known + int(extra.get("known", 0)), met + int(extra.get("met", 0)), strangers + int(extra.get("strangers", 0))
    print("the cell, sure answers: " + "; ".join(f"{t}: {a} of {c} ({100 * a / max(1, c):.1f} %), wrong {b}" for t, (a, b, c) in zip(TESTS, per)) +
          f"; all: wrong {sum(p[1] for p in per)} of {sum(p[0] for p in per)} ({100 * sum(p[1] for p in per) / max(1, sum(p[0] for p in per)):.3f} %)")
    print(f"the cell, words: {known} of {met} met words known ({100 * known / max(1, met):.1f} %), {strangers} of them with the mark of another symbol")
    for fam in FAMS:
        cells = []
        for w in (48, 128):
            kind = f"{fam}-{w}"
            rows = [every[n][kind][2] for n in names if kind in every[n] and len(every[n][kind][2]) == 3]
            a = [sum(r[i][0] for r in rows) for i in range(3)]
            b = [sum(r[i][1] for r in rows) for i in range(3)]
            cells.append(f"{kind}: " + " / ".join(f"{y} of {x} ({100 * y / max(1, x):.1f} %)" for x, y in zip(a, b)) + f"; 100 and 500 together {100 * sum(b[1:]) / max(1, sum(a[1:])):.1f} %")
        print(f"sure (probability 0.99 or more) and wrong, {fam}: " + "; ".join(cells))


if __name__ == "__main__":
    main()
