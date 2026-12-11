"""Stage 109, the runs: the cell of dmcell.py, an LSTM and a transformer on the same stories of every task of a set.

    python run109.py dev       the 19 development tasks of worlds/ (the cell was made on these)
    python run109.py test      once, after the code is frozen: the 15 formal languages of formal/ and 20 random automata
                               drawn here with a seed never used before (10900), written to automata/ before anything is taught

Every task writes its own log to logs/SET/TASK.log; a task whose log is complete is not run again. Four tasks at a time.
"""
import os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
SEED, WORKERS, KINDS = 10900, int(os.environ.get("WORKERS", 4)), 5  # (the cell and two sizes of each rival)


def complete(log):
    return os.path.exists(log) and sum(line.startswith("RESULT") for line in open(log)) >= KINDS


def one(job):
    folder, name, log = job
    if not complete(log):
        with open(log, "w") as f:
            subprocess.run([sys.executable, os.path.join(ROOT, "dmcell.py"), folder, name], stdout=f, stderr=subprocess.STDOUT)
    return name


def main():
    which = sys.argv[1]
    if which == "dev":
        sets = [("dev", os.path.join(ROOT, "worlds"))]
    else:
        folder = os.path.join(HERE, "automata")
        if not os.path.exists(folder):
            import random_dfa
            random_dfa.write(folder, 20, SEED)
        sets = [("formal", os.path.join(ROOT, "formal")), ("automata", folder)]
    jobs = []
    for tag, folder in sets:
        os.makedirs(os.path.join(HERE, "logs", tag), exist_ok=True)
        for name in sorted(d for d in os.listdir(folder) if os.path.exists(os.path.join(folder, d, "family.py"))):
            jobs.append((folder, name, os.path.join(HERE, "logs", tag, name + ".log")))
    with ThreadPoolExecutor(WORKERS) as pool:
        for name in pool.map(one, jobs):
            print("done", name, flush=True)


if __name__ == "__main__":
    main()
