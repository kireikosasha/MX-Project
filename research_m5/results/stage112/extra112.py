"""Stage 112, development only: what each exact part gives and which
learning rate suits each rival.

    python extra112.py [workers]

  * the cell taught without the stack, without the memory of the document,
    without the memory of the corpus (py-dev and en-dev);
  * the rivals and the cell with other learning rates (en-dev);
  * the memories of words, the pruned memory of the corpus, the search.

The logs go to logs/dev_extra/.
"""
import os
import sys
from concurrent.futures import ThreadPoolExecutor

from run112 import DATA, EPOCHS, HERE, ROOT, run

JOBS = [(corpus, "dm-256" + flag.replace("--", "-").replace("no-", "no"),
         ["--model", "dm", "--hidden", "256", flag, "--no-words"])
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
          ["--model", "transformer", "--hidden", "128", "--layers", "2", "--lr", "0.004"]),
         ("en-dev", "transformer-128x2-lr0.008",
          ["--model", "transformer", "--hidden", "128", "--layers", "2", "--lr", "0.008"])]
# (transformer-256x4 at 0.004 was stopped by hand after epoch 3: it was behind
# the rates 0.001 and 0.002 at every epoch)
JOBS += [("en-dev", "dm-256-lr%g" % rate, ["--model", "dm", "--hidden", "256", "--lr", str(rate), "--no-words"])
         for rate in (1e-3, 4e-3)]
# third round: the memories of words (now the default of lm.py), the memory of
# the corpus cut to the counts met at least 2, 3, 5 times (with the weights of
# run112.py dev, and taught anew) and the search into the memory of the document
MODELS = os.path.join(DATA, "models")
JOBS += [(corpus, "dm-256-words", ["--model", "dm", "--hidden", "256"]) for corpus in ("en-dev", "py-dev", "ru-dev")]
JOBS += [(corpus, "dm-256-nowords-least2", ["--model", "dm", "--hidden", "256", "--no-words", "--least", "2"])
         for corpus in ("py-dev", "en-dev")]
JOBS += [(corpus, "least__%s__dm-256-least%d" % (corpus, least),
          ["--model", "dm", "--no-words", "--least", str(least), "--load",
           os.path.join(MODELS, "%s__dm-256.pt" % corpus)])
         for corpus in ("py-dev", "en-dev") for least in (2, 3, 5)]
JOBS += [(corpus, "dm-256-mem2.9m", ["--model", "dm", "--hidden", "256", "--budget", "2.9e6"])
         for corpus in ("en-dev", "py-dev")]
JOBS += [("py-dev", "search__py-dev__dm-256",
          ["--model", "dm", "--no-words", "--load", os.path.join(MODELS, "py-dev__dm-256.pt"), "--search", "more"])]


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    logs = os.path.join(HERE, "logs", "dev_extra")
    os.makedirs(logs, exist_ok=True)
    jobs = [([sys.executable, os.path.join(ROOT, "lm.py"), "--corpus", os.path.join(DATA, corpus),
              "--epochs", str(EPOCHS), "--point", os.path.join(DATA, "models", "extra__%s__%s.point" % (corpus, label))]
             + options, os.path.join(logs, label + ".log" if "__" in label else "%s__%s.log" % (corpus, label)))
            for corpus, label, options in JOBS]
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(lambda job: run(*job), jobs))


if __name__ == "__main__":
    main()
