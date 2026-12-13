#!/bin/bash
# Stage 113, the cell reads 48 MB in pieces of 8 (named in README before the run). One job at a time;
# every epoch runs in a fresh process (--point), so that the memory cannot creep from epoch to epoch.
cd "$(dirname "$0")"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
E=${MX_ENWIK8:?set MX_ENWIK8 to the path of enwik8}
mkdir -p logs/rotate data/models
run() {
  name=$1; shift; log=logs/rotate/$name.log
  until grep -q RESULT "$log" 2>/dev/null; do
    python3 rotate113.py --enwik8 "$E" "$@" --point "data/models/$name.point" >> "$log" 2>&1 || exit 1
  done
}
run enwik8__rotate-dm-256 --test standard --hidden 256 --lr 0.002 --epochs 6
run enwik8__rotate-dm-1024 --test standard --hidden 1024 --lr 0.001 --epochs 6
