"""Stage 109, after the test run: how often the rivals are wrong when they are sure (the logs of rivalsure.py).

    python tallysure.py        (from results/stage109/)

The measure named before the run: the answers on the two long tests (100 and 500 symbols) of all the 35 tasks
together; a rival is 'sure' of an answer it gives with a probability of at least 0.99; of every rival the size with
the lower share of wrong answers among the sure ones is taken. Shown if a rival has 1 % or more, the cell 0.5 % or
less. For reference: the levels 0.9 and 0.999, the short stories, and 'at equal coverage' (as many answers of the
rival, its most sure ones, as the cell was sure of on the same test).
"""
import collections, glob, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
LEVELS = ("0.9", "0.99", "0.999")


def main():
    got = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0]))  # (kind -> (test, level) -> [sure, wrong])
    tasks = collections.defaultdict(set)
    for f in sorted(glob.glob(os.path.join(HERE, "logs", "sure", "*", "*.log"))):
        for line in open(f):
            if not line.startswith("SURE"):
                continue
            p = line.split()
            kind = p[2]
            tasks[kind].add(f)
            for part in line.split("|")[1:]:
                test = "short" if part.split()[0].startswith("every") else part.split()[0][5:]
                for level in LEVELS:
                    m = re.search(rf"sure{re.escape(level)} (\d+) wrong (\d+)", part)
                    got[kind][test, level][0] += int(m.group(1))
                    got[kind][test, level][1] += int(m.group(2))
                m = re.search(r"most-sure (\d+) wrong (\d+)", part)
                got[kind][test, "equal"][0] += int(m.group(1))
                got[kind][test, "equal"][1] += int(m.group(2))
                got[kind][test, "n"][0] += int(re.search(r" n (\d+)", part).group(1))
    cell = collections.defaultdict(lambda: [0, 0])  # (the cell, from the logs of the test run: percentages, so the counts are rounded)
    for f in sorted(glob.glob(os.path.join(HERE, "logs", "formal", "*.log")) + glob.glob(os.path.join(HERE, "logs", "automata", "*.log"))):
        for line in open(f):
            if line.startswith("RESULT") and line.split()[2] == "dm":
                for part in line.split("|")[1:]:
                    key = part.split()[0]
                    if key.startswith("alive"):
                        a, b = (float(x) for x in re.search(r"sure ([\d.]+) sure-right ([\d.]+)", part).groups())
                        sure = round(60 * a / 100)
                        cell[key[5:]][0] += sure
                        cell[key[5:]][1] += round(sure * (100 - b) / 100)
    pct = lambda s, w: f"{w} of {s} ({100 * w / max(1, s):.1f} %)"
    long_ = lambda g, level: (g["100", level][0] + g["500", level][0], g["100", level][1] + g["500", level][1])
    print(f"the cell, sure on the stories of 100 and 500 symbols, of them wrong: {pct(cell['100'][0] + cell['500'][0], cell['100'][1] + cell['500'][1])}")
    for kind in sorted(got, key=lambda k: (k.split("-")[0], int(k.split("-")[1]))):
        g = got[kind]
        print(f"\n{kind} ({len(tasks[kind])} tasks), sure and wrong:")
        for level in LEVELS:
            print(f"  probability {level} or more: 100 and 500 symbols {pct(*long_(g, level))}; short stories {pct(*g['short', level])}")
        print(f"  at equal coverage (the most sure answers, as many as the cell was sure of): 100 and 500 symbols {pct(*long_(g, 'equal'))}; short stories {pct(*g['short', 'equal'])}")
    print()
    for fam in sorted({k.split("-")[0] for k in got}):
        best = min((k for k in got if k.split("-")[0] == fam), key=lambda k: long_(got[k], "0.99")[1] / max(1, long_(got[k], "0.99")[0]))
        s, w = long_(got[best], "0.99")
        print(f"{fam}: the size with the lower share is {best}: {pct(s, w)} -> {'shown' if w >= 0.01 * s else 'not shown'} (if the cell has 0.5 % or less)")


if __name__ == "__main__":
    main()
