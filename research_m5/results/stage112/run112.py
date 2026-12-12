"""Stage 112: the runs on real text.

    python run112.py dev        the development corpora
    python run112.py test       the test corpora (once, with frozen code)

For every corpus the same models are taught on its training text and scored
in bits per byte on its test text:

    dm-256               the cell: an LSTM of 256 + the exact memories (of bytes
                         and of words) + the stack
    dm-64                the same cell with an LSTM of 64 (a fifth of the weights)
    dm-256-mem2.9m       dm-256 with the memory of the corpus cut to its 2.9 million
                         commonest counts: weights and counts together are no more
                         than the weights of transformer-256x4
    lstm-256             an LSTM with the weights of dm-256, no exact parts
    lstm-512             an LSTM with four times the weights
    transformer-128x2    a transformer with about the same number of weights
    transformer-256x4    a transformer with about seven times the weights

Then the encyclopedia is swapped: the weights taught on corpus X read the
test text of corpus Y with the memory built from the training text of Y and
no further training (dm), next to an LSTM taught on X that reads Y with
nothing to help it.

Then the general reader: dm-256 and lstm-256 are taught on the corpus no-X
(equal shares of the other corpora of the set, none of the text of X) and
read the test text of X; the cell reads it with the memory of X.

Last, the encyclopedia is enlarged: the cell reads its own test text again
with the memory of the training text plus the split "more" (text from the
same kind of sources that no model was taught on), the weights untouched.

Finished logs are skipped and a run cut short goes on from its last finished
epoch, so the command can be repeated after a break.
"""
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
DATA = os.path.join(HERE, "data")

SETS = {
    "dev": ("py-dev", "en-dev", "ru-dev"),
    "test": ("py", "c", "en", "wiki", "ru"),
}
EPOCHS = 6
MODELS = (
    # label, model, hidden, layers, learning rate.  The rates of the rivals are
    # the best on the valid text of en-dev (logs/dev_extra); the development run
    # itself was made with 2e-3 for the LSTMs and 1e-3 for the transformers.
    ("dm-256", "dm", 256, 0, 2e-3),
    ("dm-64", "dm", 64, 0, 2e-3),
    ("dm-256-mem2.9m", "dm", 256, 0, 2e-3),
    ("lstm-256", "lstm", 256, 0, 4e-3),
    ("lstm-512", "lstm", 512, 0, 4e-3),
    ("transformer-128x2", "transformer", 128, 2, 8e-3),
    ("transformer-256x4", "transformer", 256, 4, 2e-3),
)
OPTIONS = {"dm-256-mem2.9m": ["--budget", "2.9e6"]}   # weights + counts = no more than the weights of transformer-256x4
RATE = {label: rate for label, _, _, _, rate in MODELS}
SWAPPED = ("dm-256", "lstm-256")
CELL = "dm-256"
SMALL = ("ru-dev",)                 # development corpora read only by dm-256, dm-64 and lstm-256
HEAVY = threading.Semaphore(2)      # the cell keeps its memory in RAM: two at a time


def finished(path):
    return os.path.exists(path) and any(line.startswith("RESULT") for line in open(path, errors="replace"))


def run(command, path):
    if finished(path):
        return
    heavy = command[command.index("--model") + 1] == "dm"
    if heavy:
        HEAVY.acquire()
    began = time.time()
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    try:
        with open(path, "a") as out:
            code = subprocess.call(command, stdout=out, stderr=subprocess.STDOUT, env=env, cwd=ROOT)
    finally:
        if heavy:
            HEAVY.release()
    print("%s  code %d  %.0f min" % (os.path.basename(path), code, (time.time() - began) / 60), flush=True)


def main():
    which = sys.argv[1]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    corpora = SETS[which]
    logs = os.path.join(HERE, "logs", which)
    models = os.path.join(DATA, "models")
    os.makedirs(logs, exist_ok=True)
    os.makedirs(models, exist_ok=True)
    lm = [sys.executable, os.path.join(ROOT, "lm.py")]
    jobs = []
    for corpus in corpora:
        for label, model, hidden, layers, rate in MODELS:
            if corpus in SMALL and label not in ("dm-256", "dm-64", "lstm-256"):
                continue
            command = lm + ["--corpus", os.path.join(DATA, corpus), "--model", model, "--hidden", str(hidden),
                            "--epochs", str(EPOCHS), "--lr", str(rate)] + OPTIONS.get(label, [])
            if layers:
                command += ["--layers", str(layers)]
            command += ["--point", os.path.join(models, "%s__%s.point" % (corpus, label))]
            if label in SWAPPED:
                command += ["--save", os.path.join(models, "%s__%s.pt" % (corpus, label))]
            jobs.append((command, os.path.join(logs, "%s__%s.log" % (corpus, label))))
    # the long jobs first
    jobs.sort(key=lambda job: -("transformer-256" in job[1]) * 2 - ("lstm-512" in job[1]))
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(lambda job: run(*job), jobs))
    swaps = []
    for taught in corpora:
        for read in corpora:
            if taught == read:
                continue
            for label in SWAPPED:
                command = lm + ["--corpus", os.path.join(DATA, read), "--model", label.split("-")[0],
                                "--load", os.path.join(models, "%s__%s.pt" % (taught, label))]
                swaps.append((command, os.path.join(logs, "swap__%s__to__%s__%s.log" % (taught, read, label))))
    # the general reader: taught on the other corpora of the set, it reads this one
    # with the memory of this one; next to it an LSTM taught on the same mix
    general = []
    for corpus in corpora:
        for label in SWAPPED:
            name = "no-%s__%s" % (corpus, label)
            saved = os.path.join(models, name + ".pt")
            command = lm + ["--corpus", os.path.join(DATA, "no-" + corpus), "--model", label.split("-")[0],
                            "--hidden", label.split("-")[1], "--epochs", str(EPOCHS), "--lr", str(RATE[label]),
                            "--point", os.path.join(models, name + ".point"), "--save", saved]
            general.append((command, os.path.join(logs, name + ".log")))
            command = lm + ["--corpus", os.path.join(DATA, corpus), "--model", label.split("-")[0], "--load", saved]
            swaps.append((command, os.path.join(logs, "general__%s__%s.log" % (corpus, label))))
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(lambda job: run(*job), general))
    # the encyclopedia enlarged: the cell reads its own test text with the memory
    # of the training text plus text that no model was taught on
    for corpus in corpora:
        more = os.path.join(DATA, corpus, "more.bin")
        if os.path.exists(more) and os.path.getsize(more):
            command = lm + ["--corpus", os.path.join(DATA, corpus), "--model", "dm",
                            "--load", os.path.join(models, "%s__%s.pt" % (corpus, CELL)), "--more"]
            swaps.append((command, os.path.join(logs, "more__%s__%s.log" % (corpus, CELL))))
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(lambda job: run(*job), swaps))


if __name__ == "__main__":
    main()
