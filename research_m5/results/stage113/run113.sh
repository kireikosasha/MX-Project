#!/bin/bash
# Stage 113, the run on the standard test of enwik8 (named in README before it).
# One job at a time: the memory of 90 MB needs about 12 GB while it is built; stop at the first failure.
cd "$(dirname "$0")"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p logs/test data/models
run() { log=logs/test/$1.log; shift; grep -q RESULT "$log" 2>/dev/null && return; python3 lm113.py "$@" > "$log" 2>&1 || exit 1; }
run enwik8__dm-256 --corpus data/enwik8 --model dm --hidden 256 --epochs 6 --memory all --save data/models/enwik8__dm-256.pt
run enwik8__from-dm-256-memtrain --corpus data/enwik8 --model dm --hidden 256 --memory train --load data/models/enwik8__dm-256.pt
run enwik8__dm-256-mem27m --corpus data/enwik8 --model dm --hidden 256 --epochs 6 --memory all --budget 27e6
