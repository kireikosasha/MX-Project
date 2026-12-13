#!/bin/bash
cd "$(dirname "$0")"
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
python3 lm113.py --corpus data/enwik8-dev --model dm --hidden 256 --memory all --load data/models/dev__dm-256-memtrain.pt > logs/dev/enwik8-dev__from-memtrain-all.log 2>&1
python3 lm113.py --corpus data/enwik8-dev --model dm --hidden 256 --epochs 12 --memory all --save data/models/dev__dm-256-all-e12.pt > logs/dev/enwik8-dev__dm-256-all-e12.log 2>&1
