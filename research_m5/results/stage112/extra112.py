"""Stage 112, development only: what each exact part gives and which
learning rate suits each rival.

    python extra112.py [workers]

  * the cell taught without the stack, without the memory of the document,
    without the memory of the corpus (py-dev and en-dev);
  * the rivals and the cell with other learning rates (en-dev).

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
# second round: the higher rates were better for the small rivals, so the large
# rivals are tried with them too, the small ones with a rate higher still, and
# the cell with a lower and a higher rate
JOBS += [("en-dev", "transformer-256x4-lr%g" % rate,
          ["--model", "transformer", "--hidden", "256", "--layers", "4", "--lr", str(rate)])
         for rate in (2e-3, 4e-3)]
JOBS += [("en-dev", "lstm-512-lr0.004", ["--model", "lstm", "--hidden", "512", "--lr", "0.004"]),
         ("en-dev", "lstm-256-lr0.008", ["--model", "lstm", "--hidden", "256", "--lr", "0.008"]),
         ("en-dev", "transformer-128x2-lr0.004",
          ["--model", "transformer", "--hidden", "128", "--layers", "2", "--lr", "0.004"])]
JOBS += [("en-dev", "dm-256-lr%g" % rate, ["--model", "dm", "--hidden", "256", "--lr", str(rate)])
         for rate in (1e-3, 4e-3)]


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
