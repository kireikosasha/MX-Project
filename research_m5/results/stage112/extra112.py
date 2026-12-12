"""Stage 112, development only: what each exact part gives and which
learning rate suits each rival.

    python extra112.py [workers]

  * the cell taught without the stack, without the memory of the document,
    without the memory of the corpus (py-dev and en-dev);
  * the rivals of the cell's size with other learning rates (en-dev).

The logs go to logs/dev_extra/.
"""
import os
import sys
from concurrent.futures import ThreadPoolExecutor

from run112 import DATA, EPOCHS, HERE, ROOT, run

JOBS = [(corpus, "dm-256" + flag.replace("--", "-").replace("no-", "no"),
         ["--model", "dm", "--hidden", "256", flag])
        for corpus in ("py-dev", "en-dev") for flag in ("--no-stack", "--no-local", "--no-global")]
JOBS += [("en-dev", "lstm-256-lr%g" % rate, ["--model", "lstm", "--hidden", "256", "--lr", str(rate)])
         for rate in (1e-3, 4e-3)]
JOBS += [("en-dev", "transformer-128x2-lr%g" % rate,
          ["--model", "transformer", "--hidden", "128", "--layers", "2", "--lr", str(rate)])
         for rate in (5e-4, 2e-3)]


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    logs = os.path.join(HERE, "logs", "dev_extra")
    os.makedirs(logs, exist_ok=True)
    jobs = [([sys.executable, os.path.join(ROOT, "lm.py"), "--corpus", os.path.join(DATA, corpus),
              "--epochs", str(EPOCHS), "--point", os.path.join(DATA, "models", "extra__%s__%s.point" % (corpus, label))]
             + options, os.path.join(logs, "%s__%s.log" % (corpus, label)))
            for corpus, label, options in JOBS]
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(lambda job: run(*job), jobs))


if __name__ == "__main__":
    main()
