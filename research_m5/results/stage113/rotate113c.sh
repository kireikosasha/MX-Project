#!/bin/bash
# Stage 113, dm-1024 reads 88 MB in 11 pieces of 8 (named in README before the run);
# every epoch runs in a fresh process (--point).
cd "$(dirname "$0")"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
E=${MX_ENWIK8:?set MX_ENWIK8 to the path of enwik8}
mkdir -p logs/rotate data/models
name=enwik8__rotate11-dm-1024; log=logs/rotate/$name.log
until grep -q RESULT "$log" 2>/dev/null; do
  python3 rotate113.py --enwik8 "$E" --test standard --hidden 1024 --lr 0.001 --epochs 11 --point "data/models/$name.point" >> "$log" 2>&1 || exit 1
done
