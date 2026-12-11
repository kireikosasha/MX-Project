"""Stage 109, after the test run: how often the rivals are wrong when they are sure (rivalsure.py), a task a log.

    python runsure.py [WORKERS]

Writes logs/sure/SET/TASK.log for the 15 formal languages and the 20 automata of the test run; a task whose log is
complete (four rivals) is not run again.
"""
import os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))


def one(job):
    folder, tag, name = job
    log = os.path.join(HERE, "logs", "sure", tag, name + ".log")
    if not (os.path.exists(log) and sum(line.startswith("SURE") for line in open(log)) >= 4):
        with open(log, "w") as f:
            subprocess.run([sys.executable, os.path.join(ROOT, "rivalsure.py"), folder, name, "--logs", os.path.join(HERE, "logs", tag)],
                           stdout=f, stderr=subprocess.STDOUT)
    return name


def main():
    jobs = []
    for tag, folder in (("formal", os.path.join(ROOT, "formal")), ("automata", os.path.join(HERE, "automata"))):
        os.makedirs(os.path.join(HERE, "logs", "sure", tag), exist_ok=True)
        jobs += [(folder, tag, name) for name in sorted(os.listdir(folder)) if os.path.exists(os.path.join(folder, name, "family.py"))]
    with ThreadPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as pool:
        for name in pool.map(one, jobs):
            print("done", name, flush=True)


if __name__ == "__main__":
    main()
