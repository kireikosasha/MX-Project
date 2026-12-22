#!/bin/bash
# Stage 135: the narrow readers with the bigger library, no teaching.  The kept cells of stage 129 (dm-128 and dm-64,
# 33 epochs with 900 MB) read the standard test with 900 MB and with the library of 8.12 GB; the debug cells of stage
# 130 (dm-32, dm-16) read valid the same way.  MX_ENWIK8 is the path of enwik8.
cd "$(dirname "$0")"
E8=${MX_ENWIK8:?the path of enwik8}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
OLD=../stage123/data/cache-foreign
BIG=../stage131/data/cache-foreign-big
K=../stage129/data/models
if [ "$1" = test ]; then
  : > logs/swap135-test.log
  : > logs/swap135-strict.log
  for F in $OLD $BIG; do
    python3 ../stage133/swap133.py --enwik8 "$E8" --split test --mask ../stage131/data/test-copies.npy --foreign $F \
      --keep $K/enwik8__rotate124-foreign-s128-depth2-dm-128-e33.keep \
      $K/enwik8__rotate124-foreign-s64-depth2-dm-64-e33.keep >> logs/swap135-test.log 2>&1 || exit 1
    python3 ../stage133/swap133.py --enwik8 "$E8" --split test --mask ../stage131/data/strict/test-copies.npy \
      --foreign $F --keep $K/enwik8__rotate124-foreign-s128-depth2-dm-128-e33.keep \
      $K/enwik8__rotate124-foreign-s64-depth2-dm-64-e33.keep >> logs/swap135-strict.log 2>&1 || exit 1
  done
  python3 decide135.py | tee logs/decision.txt
else
  : > logs/swap135-valid.log
  for F in $OLD $BIG; do
    python3 ../stage133/swap133.py --enwik8 "$E8" --split valid --mask ../stage131/data/valid-copies.npy --foreign $F \
      --keep ../stage130/data/models/enwik8__dev-dm-32-e11-foreign.keep \
      ../stage130/data/models/enwik8__dev-dm-16-e11-foreign.keep >> logs/swap135-valid.log 2>&1 || exit 1
  done
  cat logs/swap135-valid.log
fi
