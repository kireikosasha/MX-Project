#!/bin/bash
# Stage 133: the reading by pages on the standard test.  First the pair where no later version can be (the cell of
# stage 124 without the encyclopedia against the cell with 900 MB), then the swap (900 MB against the bigger library,
# the same weights).  MX_ENWIK8 is the path of enwik8.
cd "$(dirname "$0")"
E8=${MX_ENWIK8:?the path of enwik8}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
K=../stage124/data/models
python3 where133.py --enwik8 "$E8" --split test --old $K/enwik8__control124-bytes-s256-dm-256-e33.keep \
  --new $K/enwik8__rotate124-foreign-s256-depth2-dm-256-e33.keep --new-foreign ../stage123/data/cache-foreign \
  --strict ../stage131/data/strict/test-copies.npy > logs/where133-test-900.log 2>&1 || exit 1
python3 where133.py --enwik8 "$E8" --split test --old $K/enwik8__rotate124-foreign-s256-depth2-dm-256-e33.keep \
  --old-foreign ../stage123/data/cache-foreign --new $K/enwik8__rotate124-foreign-s256-depth2-dm-256-e33.keep \
  --new-foreign ../stage131/data/cache-foreign-big --strict ../stage131/data/strict/test-copies.npy \
  > logs/where133-test-big.log 2>&1 || exit 1
echo "where133 done" >> logs/where133-test-big.log
