"""Stage 109, the table: of every task, what the cell, the LSTMs and the transformers answer on the three tests.

    python tally.py logs/dev [logs/formal logs/random ...]

A model is exact on a task when it answers every story of the three tests (all the short ones, 60 long ones of 100
symbols, 60 of 500). The cell is one machine a task, chosen on the taught stories alone. Of a rival, both sizes are
shown, and the rival is counted exact when either size is: the choice among its sizes is made on the tests, in its favour.
"""
import collections, glob, os, re, sys


def read(folder):
    rows = collections.OrderedDict()
    for f in sorted(glob.glob(os.path.join(folder, "*.log"))):
        for line in open(f):
            if line.startswith("RESULT"):
                p = line.split()
                tests = [float(x) for x in re.findall(r"\| \S+ ([\d.]+)", line)]
                sure = [(float(a), float(b)) for a, b in re.findall(r"sure ([\d.]+) (?:sure-right|sr) ([\d.]+)", line)]
                extra = dict(zip(p[3::2], p[4::2]))
                rows.setdefault(p[1], {})[p[2]] = (tests, sure, extra)
    return rows


def sizes(tests, name):
    """How many stories each of the three tests of a task has: every story up to the short length, 60 and 60."""
    import itertools
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from worlds import strict
    for folder in ("worlds", "formal", os.path.join("results", "stage109", "automata")):
        f = os.path.join(sys.path[0], folder, name, "family.py")
        if os.path.exists(f):
            k = len(strict.load(f)[0])
            short = {2: 14, 3: 9, 4: 8, 5: 7, 6: 7, 7: 6, 8: 6}.get(k, 5)
            return [sum(k ** n for n in range(1, short + 1)), 60, 60]
    return [0, 60, 60]


def main():
    total = collections.Counter()
    for folder in sys.argv[1:]:
        rows = read(folder)
        count = collections.Counter()
        print(f"\n{folder}: {len(rows)} tasks (short / 100 / 500 symbols, % of stories answered)")
        for name, kinds in rows.items():
            cells = []
            for kind, (tests, sure, extra) in kinds.items():
                exact = bool(tests) and all(t == 100.0 for t in tests)
                fam = kind.split("-")[0]
                if exact:
                    count[fam, name] = 1
                text = "/".join(f"{t:.0f}" if t == int(t) else f"{t:.2f}" for t in tests)
                if kind == "dm":
                    false = sum(round(a * (100 - b) / 100, 3) for a, b in sure)
                    text += f" [{extra.get('bank', '-')}, taught {extra.get('taught')}, {extra.get('rows')} rows, sure {'/'.join(f'{a:.0f}' for a, _ in sure)}" + \
                            (", SURE AND WRONG" if false > 0 else "") + "]"
                    for (a, b), n in zip(sure, sizes(tests, name)):
                        count["sure", name] += round(n * a / 100)
                        count["sure and wrong", name] += round(n * a / 100 * (100 - b) / 100)
                cells.append(f"{kind} {'EXACT' if exact else text}" if kind != "dm" else f"{kind} {'EXACT ' if exact else ''}{text}")
            print(f"  {name}: " + "; ".join(cells))
        for fam in ("dm", "lstm", "transformer"):
            n = sum(v for (k, _), v in count.items() if k == fam)
            total[fam] += n
            print(f"  exact, {fam}: {n} of {len(rows)}")
        sure, wrong = (sum(v for (k, _), v in count.items() if k == w) for w in ("sure", "sure and wrong"))
        total["sure answers of dm"] += sure
        total["of them wrong"] += wrong
        print(f"  sure answers of dm: {sure}, of them wrong: {wrong}")
        total["tasks"] += len(rows)
    if len(sys.argv) > 2:
        print("\nall: " + ", ".join(f"{k} {v}" for k, v in sorted(total.items())))


if __name__ == "__main__":
    main()
