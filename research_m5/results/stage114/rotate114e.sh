#!/bin/bash
# Stage 114: the question of colab/enwik8_114.ipynb on the processor - dm-1024 with the guesses of the memories goes
# over the 88 MB three times (33 epochs, --lr 0.001); thresholds those of the notebook, named before any run of it.
cd "$(dirname "$0")"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
E=${MX_ENWIK8:?set MX_ENWIK8 to the path of enwik8}
mkdir -p logs data/models
name=enwik8__rotate114-guesses-dm-1024-e33; log=logs/$name.log
until grep -q RESULT "$log" 2>/dev/null; do
  python3 rotate114t.py --guesses 1 --enwik8 "$E" --test standard --hidden 1024 --lr 0.001 --epochs 33 \
    --cache data/cache-standard --point "data/models/$name.point" >> "$log" 2>&1 || exit 1
done
