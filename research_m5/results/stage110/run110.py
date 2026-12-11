"""Stage 110, the runs: the cell of dmcell.py (the exact search first), an LSTM, an LSTM with a stack and a transformer
on the same stories.

    python run110.py dev       30 development tasks drawn with seed 4343 (10 of each kind: a finite state, counters, order)
    python run110.py test      once, after the code is frozen:
                               - 30 tasks drawn here with a seed never used before (11000), written to ladder/ before
                                 anything is taught: the cell and every rival;
                               - the 35 tasks of the test of stage 109 (the 15 formal languages of formal/ and the 20
                                 automata of ../stage109/automata/): the cell and the LSTM with a stack. The LSTM and the
                                 transformer were taught on the same stories in stage 109 (../stage109/logs/).

Every task writes its own log to logs/SET/TASK.log; a task whose log is complete is not run again. Four tasks at a time.
"""
import os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
SEEDS, WORKERS = {"dev": 4343, "test": 11000}, int(os.environ.get("WORKERS", 4))
ALL, OLD = ["dm", "lstm", "stack", "transformer"], ["dm", "stack"]


def one(job):
    folder, name, log, kinds = job
    need = sum(1 if k == "dm" else 2 for k in kinds)  # (the cell and two sizes of each rival)
    if not (os.path.exists(log) and sum(line.startswith("RESULT") for line in open(log)) >= need):
        with open(log, "w") as f:
            subprocess.run([sys.executable, os.path.join(ROOT, "dmcell.py"), folder, name, "--kinds"] + kinds, stdout=f, stderr=subprocess.STDOUT)
    return name


def main():
    which = sys.argv[1]
    folder = os.path.join(HERE, "ladder" if which == "test" else "ladder_dev")
    if not os.path.exists(folder):
        import random_ladder
        random_ladder.write(folder, 10, SEEDS[which])
    sets = [("ladder" if which == "test" else "dev", folder, ALL)]
    if which == "test":
        sets += [("formal", os.path.join(ROOT, "formal"), OLD), ("automata", os.path.join(ROOT, "results", "stage109", "automata"), OLD)]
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
