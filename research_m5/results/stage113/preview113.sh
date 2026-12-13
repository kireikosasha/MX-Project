#!/bin/bash
# Stage 113, the question of colab/enwik8.ipynb on a processor (named in README before the run).
# One job at a time: the memory of 90 MB needs about 13 GB while it is built; stop at the first failure.
cd "$(dirname "$0")"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p logs/preview data/models
run() { log=logs/preview/$1.log; shift; grep -q RESULT "$log" 2>/dev/null && return; python3 lm113.py "$@" >> "$log" 2>&1 || exit 1; }
run enwik8__dm-1024 --corpus data/enwik8 --model dm --hidden 1024 --lr 0.001 --epochs 6 --memory all --point data/models/preview__dm-1024.point
run enwik8__dm-512 --corpus data/enwik8 --model dm --hidden 512 --lr 0.0015 --epochs 6 --memory all --point data/models/preview__dm-512.point
