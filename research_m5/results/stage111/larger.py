"""Stages 110 and 111, a look ahead on a processor at the question of the notebook: do the rivals catch up when they
are made larger and taught on more stories? Here they are twice as wide as the largest rival of the test runs (256)
and are taught on twice the stories (4000); the notebook gives them 512 and 8000 on a graphics card.

    python larger.py run       the rivals on six tasks in symbols (set B of stage 110) and the six tasks of the same
                               numbers in words (the ladder of stage 111): 11, 13, 15 (counters), 21, 23, 25 (order)
    python larger.py           the table: the cell (from the logs of the test runs, 2000 stories), the rivals of the
                               test runs and the larger rivals, on the same tests

The tasks were named before the run. The cell is not taught again.
"""
import importlib.util, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
S110 = os.path.join(ROOT, "results", "stage110")
NUMBERS, WIDTH, STORIES = ("11", "13", "15", "21", "23", "25"), 256, 4000
SETS = {"symbols": ("dmcell.py", os.path.join(S110, "ladder"), os.path.join(S110, "logs", "ladder")),
        "words": ("marks.py", os.path.join(HERE, "ladder"), os.path.join(HERE, "logs", "ladder"))}
FAMS = ("lstm", "stack", "transformer")


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def names(folder):
    return sorted(d for d in os.listdir(folder) if d[:2] in NUMBERS and os.path.exists(os.path.join(folder, d, "family.py")))


def one(job):
    script, folder, name, log = job
    if not (os.path.exists(log) and sum(line.startswith("RESULT") for line in open(log)) >= 3):
        with open(log, "w") as f:
            subprocess.run([sys.executable, os.path.join(ROOT, script), folder, name, "--kinds", *FAMS, "--widths", str(WIDTH), "--stories", str(STORIES)],
                           stdout=f, stderr=subprocess.STDOUT)
    return name


def run():
    jobs = []
    for tag, (script, folder, _) in SETS.items():
        os.makedirs(os.path.join(HERE, "logs", "larger", tag), exist_ok=True)
        jobs += [(script, folder, name, os.path.join(HERE, "logs", "larger", tag, name + ".log")) for name in names(folder)]
    with ThreadPoolExecutor(int(os.environ.get("WORKERS", 4))) as pool:
        for name in pool.map(one, jobs):
            print("done", name, flush=True)


def table():
    readers = {"symbols": load(os.path.join(S110, "tally.py"), "tally110").read, "words": load(os.path.join(HERE, "tally.py"), "tally111").read}
    for tag, (_, folder, logs) in SETS.items():
        small, big = readers[tag](logs), readers[tag](os.path.join(HERE, "logs", "larger", tag))
        cell = "dm" if tag == "symbols" else "dm-weighed"
        kinds = [cell] + [f"{fam}-{w}" for fam in FAMS for w in (48, 128)] + [f"{fam}-{WIDTH}" for fam in FAMS]
        print(f"\n{tag} (short / 100 / 500, % of last answers right):")
        total = {}
        for name in names(folder):
            cells = []
            for kind in kinds:
                row = (big if kind.endswith(f"-{WIDTH}") else small).get(name, {}).get(kind)
                if row and len(row[0]) == 3:
                    total.setdefault(kind, []).append(row[0])
                    cells.append(f"{kind} " + ("EXACT" if all(t == 100.0 for t in row[0]) else "/".join(f"{t:.0f}" if t == int(t) else f"{t:.1f}" for t in row[0])))
            print(f"  {name}: " + "; ".join(cells))
        print("  the mean of the tasks, and the tasks answered exactly:")
        for kind in kinds:
            got = total.get(kind, [])
            if got:
                m = [sum(t[i] for t in got) / len(got) for i in range(3)]
                print(f"    {kind}: {m[0]:.1f} / {m[1]:.1f} / {m[2]:.1f}   (the mean of the three {sum(m) / 3:.1f}); exact on {sum(all(x == 100.0 for x in t) for t in got)} of {len(got)}")
        for fam in FAMS:
            rows = [big[n][f"{fam}-{WIDTH}"] for n in names(folder) if f"{fam}-{WIDTH}" in big.get(n, {})]
            conf = [r[2]["conf"] if tag == "symbols" else r[2] for r in rows]
            conf = [c for c in conf if len(c) == 3]
            sure, wrong = sum(c[1][0] + c[2][0] for c in conf), sum(c[1][1] + c[2][1] for c in conf)
            print(f"    {fam}-{WIDTH}, sure (probability 0.99 or more) on the stories of 100 and 500: {sure}, of them wrong {wrong} ({100 * wrong / max(1, sure):.1f} %)")


if __name__ == "__main__":
    run() if sys.argv[1:] == ["run"] else table()
