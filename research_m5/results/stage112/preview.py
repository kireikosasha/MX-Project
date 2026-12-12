"""A look at the question for the graphics card on the processor (stage 112).

colab/text.ipynb asks whether the cell keeps its lead against rivals tens of
times larger.  Here, on the same test corpora and with the same lm.py, two of
those rivals are taught on the processor, as far as four cores allow:

    lstm-1024           (4.7 million weights) on all five corpora
    transformer-512x6   (19.4 million weights, a window of 512 bytes) on ru,
                        the corpus where the lead of the cell was smallest

Six epochs, the weights of the epoch where valid reads best, the learning
rates of the notebook (not tuned here), no dropout.  The cell is not taught
again: its numbers are those of the test run (logs/test).  Two queues side by
side, two threads each.

    python results/stage112/preview.py run      (from research_m5/, after prep.py test)
    python results/stage112/preview.py tally
"""
import os, subprocess, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
DATA = os.path.join(HERE, "data")
LOGS = os.path.join(HERE, "logs", "preview")
CORPORA = ("py", "c", "en", "wiki", "ru")
EPOCHS = 6
LSTM = ("lstm-1024", ["--model", "lstm", "--hidden", "1024", "--lr", "0.002"])
TRANSFORMER = ("transformer-512x6", ["--model", "transformer", "--hidden", "512", "--layers", "6",
                                     "--context", "512", "--lr", "0.001"])
QUEUES = ([("ru", TRANSFORMER)],
          [(c, LSTM) for c in ("ru", "en", "wiki", "py", "c")])


def finished(path):
    return os.path.exists(path) and any(line.startswith("RESULT") for line in open(path, errors="replace"))


def queue(jobs):
    for corpus, (label, options) in jobs:
        path = os.path.join(LOGS, "%s__%s.log" % (corpus, label))
        if finished(path):
            continue
        command = [sys.executable, os.path.join(ROOT, "lm.py"), "--corpus", os.path.join(DATA, corpus),
                   "--epochs", str(EPOCHS), "--point", os.path.join(DATA, "models", "preview__%s__%s.point" % (
                       corpus, label))] + options
        env = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2")
        began = time.time()
        with open(path, "a") as out:
            code = subprocess.call(command, stdout=out, stderr=subprocess.STDOUT, env=env, cwd=ROOT)
        print("%s  code %d  %.0f min" % (os.path.basename(path), code, (time.time() - began) / 60), flush=True)


def result(path):
    """test bits, weights, and the valid bits of each epoch."""
    test, weights, valid = None, None, []
    for line in open(path, errors="replace") if os.path.exists(path) else []:
        part = line.split()
        if line.startswith("RESULT"):
            weights, test = int(part[4]), float(part[8])
        elif line.startswith("epoch") and "valid" in line:
            valid.append(float(part[-1]))
    return test, weights, valid


def tally():
    rows = {}
    for corpus in CORPORA:
        for label in ("dm-256", "transformer-256x4"):
            rows[(corpus, label)] = result(os.path.join(HERE, "logs", "test", "%s__%s.log" % (corpus, label)))
        for label in (LSTM[0], TRANSFORMER[0]):
            rows[(corpus, label)] = result(os.path.join(LOGS, "%s__%s.log" % (corpus, label)))
    labels = ("dm-256", "transformer-256x4", LSTM[0], TRANSFORMER[0])
    print("Bits per byte on the test text (the cell and transformer-256x4 from the test run)")
    print("%-8s" % "corpus" + "".join("%20s" % l for l in labels))
    weights = {l: next((rows[(c, l)][1] for c in CORPORA if rows[(c, l)][1]), None) for l in labels}
    print("%-8s" % "weights" + "".join("%20s" % (weights[l] or "-") for l in labels))
    for c in CORPORA:
        print("%-8s" % c + "".join("%20s" % ("%.4f" % rows[(c, l)][0] if rows[(c, l)][0] else "-") for l in labels))
    print()
    print("valid bits by epoch (the weights of the best epoch are kept)")
    for c in CORPORA:
        for l in (LSTM[0], TRANSFORMER[0]):
            v = rows[(c, l)][2]
            if v:
                print("%-6s %-20s %s  best: epoch %d" % (c, l, " ".join("%.4f" % x for x in v), 1 + v.index(min(v))))
    print()
    print("The rules named before the preview (README, stage 112)")
    done = [c for c in CORPORA if rows[(c, LSTM[0])][0]]
    ahead = [c for c in done if rows[(c, "dm-256")][0] < rows[(c, LSTM[0])][0]]
    if len(done) == len(CORPORA):
        verdict = "holds" if len(ahead) >= 4 else "weak" if len(ahead) >= 2 else "does not hold"
        print("1 against lstm-1024: the cell ahead on %d of 5 corpora -> %s" % (len(ahead), verdict))
    else:
        print("1 against lstm-1024: %d of 5 corpora done, the cell ahead on %d -> not named yet" % (len(done), len(ahead)))
    cell, big = rows[("ru", "dm-256")][0], rows[("ru", TRANSFORMER[0])][0]
    if big:
        print("2 against transformer-512x6 on ru: the cell %.4f, the transformer %.4f -> %s (the cell needs %.1f %% %s bits)" % (
            cell, big, "holds" if cell < big else "does not hold", abs(100 * (1 - cell / big)),
            "fewer" if cell < big else "more"))
    else:
        print("2 against transformer-512x6 on ru: not done yet")


def main():
    if sys.argv[1] == "tally":
        return tally()
    os.makedirs(LOGS, exist_ok=True)
    os.makedirs(os.path.join(DATA, "models"), exist_ok=True)
    threads = [threading.Thread(target=queue, args=(q,)) for q in QUEUES]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


if __name__ == "__main__":
    main()
