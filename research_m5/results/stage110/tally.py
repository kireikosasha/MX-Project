"""Stage 110, the table: of every task, what the cell, the LSTMs, the LSTMs with a stack and the transformers answer.

    python tally.py logs/ladder [logs/formal+../stage109/logs/formal logs/automata+../stage109/logs/automata ...]

A model is exact on a task when it answers every story of the three tests (all the short ones, 60 long ones of 100
symbols, 60 of 500). The cell is one machine a task, chosen on the taught stories alone. Of a rival, both sizes are
shown, and the rival is counted exact when either size is: the choice among its sizes is made on the tests, in its favour.
Of the tasks of the ladder the counts are also given by the kind of the task (the word after its number).
FOLDER+FOLDER puts together the logs of one set of tasks made in two stages (the same stories, the same tests).
"""
import collections, glob, os, re, sys


def read(folders):
    """The results of the logs of a folder; of FOLDER+FOLDER, of both (the rivals taught on the same stories in an
    earlier stage), the first folder first: what it has of a model is not taken from the second."""
    rows = collections.OrderedDict()
    for folder in folders.split("+"):
        for f in sorted(glob.glob(os.path.join(folder, "*.log"))):
            for line in open(f):
                if line.startswith("RESULT"):
                    p = line.split()
                    tests = [float(x) for x in re.findall(r"\| \S+ ([\d.]+)", line)]
                    sure = [(float(a), float(b)) for a, b in re.findall(r"sure ([\d.]+) (?:sure-right|sr) ([\d.]+)", line)]
                    extra = dict(zip(p[3::2], p[4::2]))
                    extra["conf"] = [(int(a), int(b)) for a, b in re.findall(r"sure99 (\d+) wrong (\d+)", line)]
                    rows.setdefault(p[1], collections.OrderedDict()).setdefault(p[2], (tests, sure, extra))
    return rows


def sizes(tests, name):
    """How many stories each of the three tests of a task has: every story up to the short length, 60 and 60."""
    import itertools
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from worlds import strict
    for folder in ("worlds", "formal", os.path.join("results", "stage109", "automata"), os.path.join("results", "stage110", "ladder"),
                   os.path.join("results", "stage110", "ladder_dev")):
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
        count, long = collections.Counter(), {"dm": [0, 0]}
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
                    for i, ((a, b), n) in enumerate(zip(sure, sizes(tests, name))):
                        count["sure", name] += round(n * a / 100)
                        count["sure and wrong", name] += round(n * a / 100 * (100 - b) / 100)
                        if i:  # (the two long tests)
                            long["dm"][0] += round(n * a / 100)
                            long["dm"][1] += round(n * a / 100 * (100 - b) / 100)
                else:
                    for a, b in extra["conf"][1:]:  # (absent in the logs of stage 109)
                        long.setdefault(kind, [0, 0])
                        long[kind][0] += a
                        long[kind][1] += b
                cells.append(f"{kind} {'EXACT' if exact else text}" if kind != "dm" else f"{kind} {'EXACT ' if exact else ''}{text}")
            print(f"  {name}: " + "; ".join(cells))
        for fam in ("dm", "lstm", "stack", "transformer"):
            n = sum(v for (k, _), v in count.items() if k == fam)
            total[fam] += n
            print(f"  exact, {fam}: {n} of {len(rows)}")
        kinds = sorted({name.split("-")[1] for name in rows})
        if len(kinds) > 1 and set(kinds) <= {"finite", "count", "order"}:
            for kind in kinds:
                names = [name for name in rows if name.split("-")[1] == kind]
                print(f"    {kind} ({len(names)}): " + ", ".join(f"{fam} {sum(count[fam, name] for name in names)}" for fam in ("dm", "lstm", "stack", "transformer")))
        sure, wrong = (sum(v for (k, _), v in count.items() if k == w) for w in ("sure", "sure and wrong"))
        total["sure answers of dm"] += sure
        total["of them wrong"] += wrong
        print(f"  sure answers of dm: {sure}, of them wrong: {wrong}")
        print("  on the stories of 100 and 500 symbols, sure (a rival: probability 0.99 or more) and wrong: " +
              "; ".join(f"{k} {w} of {n}" + (f" ({100 * w / n:.2f} %)" if n else "") for k, (n, w) in long.items()))
        total["tasks"] += len(rows)
    if len(sys.argv) > 2:
        print("\nall: " + ", ".join(f"{k} {v}" for k, v in sorted(total.items())))


if __name__ == "__main__":
    main()
