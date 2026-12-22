#!/bin/bash
# Stage 133: kept cells read with another library, no teaching.  MX_ENWIK8 is the path of enwik8.
cd "$(dirname "$0")"
E8=${MX_ENWIK8:?the path of enwik8}
BIG=../stage131/data/cache-foreign-big
OLD=../stage123/data/cache-foreign
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
python3 swap133.py --enwik8 "$E8" --split valid --mask ../stage131/data/valid-copies.npy --foreign $BIG \
  --keep ../stage123/data/models/enwik8__dev-dm-256-e11-foreign.keep \
  ../stage123/data/models/enwik8__dev-dm-256-e11-foreign-seed1.keep \
  ../stage125/data/models/enwik8__dev-dm-64-e11-foreign.keep > logs/swap133-valid.log 2>&1 || exit 1
python3 swap133.py --enwik8 "$E8" --split valid --mask ../stage131/data/valid-copies.npy --foreign $OLD \
  --keep ../stage123/data/models/enwik8__dev-dm-256-e11-foreign.keep \
  ../stage131/data/models/enwik8__dev-dm-256-e11-big.keep > logs/swap133-back.log 2>&1 || exit 1
python3 swap133.py --enwik8 "$E8" --split test --mask ../stage131/data/test-copies.npy --foreign $BIG \
  --keep ../stage124/data/models/enwik8__rotate124-foreign-s256-depth2-dm-256-e33.keep \
  > logs/swap133-test.log 2>&1 || exit 1
python3 decide133.py | tee logs/decision.txt
