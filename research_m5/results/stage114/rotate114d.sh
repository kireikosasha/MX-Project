#!/bin/bash
# Stage 114: dm-1024 with the guesses of the memories reads the 88 MB once (11 epochs, as dm-1024 without them in
# stage 113; named in README before the run; run only if decide114.py takes the guesses).
cd "$(dirname "$0")"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
E=${MX_ENWIK8:?set MX_ENWIK8 to the path of enwik8}
mkdir -p logs data/models
name=enwik8__rotate114-guesses-dm-1024-e11; log=logs/$name.log
until grep -q RESULT "$log" 2>/dev/null; do
  python3 rotate114t.py --guesses 1 --enwik8 "$E" --test standard --hidden 1024 --lr 0.001 --epochs 11 \
    --cache data/cache-standard --point "data/models/$name.point" >> "$log" 2>&1 || exit 1
done
