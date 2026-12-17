#!/bin/bash
# Stage 114, named in README before the run: dm-2048 with the cell chosen by two seeds on valid
# (logs/dev/decision-d.txt), 33 epochs (the 88 MB three times), --lr 0.0007, on the standard test: the question of
# the Colab notebook, on the processor. MX_SEED=N (default 0) repeats it with another seed (logs ...-seedN.log).
cd "$(dirname "$0")"
E=${MX_ENWIK8:?set MX_ENWIK8 to the path of enwik8}
G=$(tail -n 1 logs/dev/decision-d.txt | awk '{print $3}')
case "$G" in 1|3|5) ;; *) echo "no cell in logs/dev/decision-d.txt"; exit 1;; esac
NAME=$(python3 -c "print({1: 'guesses', 3: 'lift', 5: 'second'}[$G])")
SEED=${MX_SEED:-0}
TAIL=$([ "$SEED" = 0 ] || echo "-seed$SEED")
mkdir -p logs data/models
log=logs/enwik8__rotate114-$NAME-dm-2048-e33$TAIL.log
until grep -q RESULT "$log" 2>/dev/null; do
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python3 rotate114t.py --guesses "$G" --seed "$SEED" --enwik8 "$E" --test standard \
    --hidden 2048 --lr 0.0007 --epochs 33 --cache data/cache-standard \
    --point "data/models/enwik8__rotate114-$NAME-dm-2048-e33$TAIL.point" >> "$log" 2>&1 || exit 1
done
