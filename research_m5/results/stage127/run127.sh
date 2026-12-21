#!/bin/bash
# Stage 127: where on the test the encyclopedia takes its bits (where127.py over the two kept cells of stage 124).
E8=${MX_ENWIK8:?}
cd "$(dirname "$0")"
mkdir -p logs data
grep -q "where127 done" logs/where127.log 2>/dev/null && exit 0
M=../stage124/data/models
OMP_NUM_THREADS=4 python3 where127.py --enwik8 $E8 --mask ../stage124/data/test-copies.npy \
  --with $M/enwik8__rotate124-foreign-s256-depth2-dm-256-e33.keep \
  --without $M/enwik8__control124-bytes-s256-dm-256-e33.keep --save data/where127.npz > logs/where127.log 2>&1
