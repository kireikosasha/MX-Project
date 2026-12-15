#!/bin/bash
# Stage 114: dm-2048 with the guesses of the memories reads the 88 MB once (11 epochs, as dm-1024 with them; a look on the
# processor at the question of colab/enwik8_114.ipynb; named in README before the run).
cd "$(dirname "$0")"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
E=${MX_ENWIK8:?set MX_ENWIK8 to the path of enwik8}
mkdir -p logs data/models
name=enwik8__rotate114-guesses-dm-2048-e11; log=logs/$name.log
until grep -q RESULT "$log" 2>/dev/null; do
  python3 rotate114t.py --guesses 1 --enwik8 "$E" --test standard --hidden 2048 --lr 0.0007 --epochs 11 \
    --cache data/cache-standard --point "data/models/$name.point" >> "$log" 2>&1 || exit 1
done
