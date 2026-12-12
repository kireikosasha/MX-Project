"""Stage 111, the runs: the stories are told in words (marks.py). The cell (the marks found exactly, then the exact
search of stage 110), an LSTM, an LSTM with a stack and a transformer on the same stories in words.

    python run111.py dev       the cell only, on the 19 tasks of worlds/ and the 30 development tasks of
                               ../stage110/ladder_dev (seed 4343)
    python run111.py test      once, after the code is frozen: the cell and every rival on
                               - 30 tasks drawn here with a seed never used before (11100), written to ladder/ before
                                 anything is taught;
                               - the 15 formal languages of formal/.

Every task writes its own log to logs/SET/TASK.log; a task whose log is complete is not run again. Four tasks at a time.
"""
import os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
SEED, WORKERS = 11100, int(os.environ.get("WORKERS", 4))
ALL, CELL = ["dm", "lstm", "stack", "transformer"], ["dm"]


def one(job):
    folder, name, log, kinds = job
    need = sum(3 if k == "dm" else 2 for k in kinds)  # (the cell prints three lines, each rival two sizes)
    if not (os.path.exists(log) and sum(line.startswith("RESULT") for line in open(log)) >= need):
        with open(log, "w") as f:
            subprocess.run([sys.executable, os.path.join(ROOT, "marks.py"), folder, name, "--kinds"] + kinds, stdout=f, stderr=subprocess.STDOUT)
    return name


def main():
    which = sys.argv[1]
    if which == "test":
        folder = os.path.join(HERE, "ladder")
        if not os.path.exists(folder):
            import random_ladder
            random_ladder.write(folder, 10, SEED)
        sets = [("ladder", folder, ALL), ("formal", os.path.join(ROOT, "formal"), ALL)]
    else:
        sets = [("dev_worlds", os.path.join(ROOT, "worlds"), CELL), ("dev_ladder", os.path.join(ROOT, "results", "stage110", "ladder_dev"), CELL)]
    jobs = []
    for tag, folder, kinds in sets:
        os.makedirs(os.path.join(HERE, "logs", tag), exist_ok=True)
        jobs += [(folder, name, os.path.join(HERE, "logs", tag, name + ".log"), kinds)
                 for name in sorted(d for d in os.listdir(folder) if os.path.exists(os.path.join(folder, d, "family.py")))]
    with ThreadPoolExecutor(WORKERS) as pool:
        for name in pool.map(one, jobs):
            print("done", name, flush=True)


if __name__ == "__main__":
    main()
