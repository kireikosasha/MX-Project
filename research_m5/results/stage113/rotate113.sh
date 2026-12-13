#!/bin/bash
# Stage 113, the cell reads 48 MB in pieces of 8 (named in README before the run). One job at a time.
cd "$(dirname "$0")"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
E=${MX_ENWIK8:?set MX_ENWIK8 to the path of enwik8}
mkdir -p logs/rotate
run() { log=logs/rotate/$1.log; shift; grep -q RESULT "$log" 2>/dev/null && return; python3 rotate113.py --enwik8 "$E" "$@" > "$log" 2>&1 || exit 1; }
run enwik8__rotate-dm-256 --test standard --hidden 256 --lr 0.002 --epochs 6
run enwik8__rotate-dm-1024 --test standard --hidden 1024 --lr 0.001 --epochs 6
