#!/bin/bash
# Stage 113, dm-256 reads 88 MB in 11 pieces of 8 (named in README before the run).
cd "$(dirname "$0")"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
E=${MX_ENWIK8:?set MX_ENWIK8 to the path of enwik8}
mkdir -p logs/rotate
log=logs/rotate/enwik8__rotate11-dm-256.log
grep -q RESULT "$log" 2>/dev/null || python3 rotate113.py --enwik8 "$E" --test standard --hidden 256 --lr 0.002 --epochs 11 > "$log" 2>&1
