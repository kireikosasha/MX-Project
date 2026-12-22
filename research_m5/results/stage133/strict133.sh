#!/bin/bash
# Stage 133: the strict reading -- the same cells without every place whose context of 64 bytes only the foreign text
# knows (stage131/strict131.py), on valid and on the standard test, with 900 MB and with the bigger library.
cd "$(dirname "$0")"
E8=${MX_ENWIK8:?the path of enwik8}
BIG=../stage131/data/cache-foreign-big
OLD=../stage123/data/cache-foreign
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
: > logs/swap133-strict.log
for F in $OLD $BIG; do
  python3 swap133.py --enwik8 "$E8" --split valid --mask ../stage131/data/strict/valid-copies.npy --foreign $F \
    --keep ../stage123/data/models/enwik8__dev-dm-256-e11-foreign.keep \
    ../stage123/data/models/enwik8__dev-dm-256-e11-foreign-seed1.keep \
    ../stage125/data/models/enwik8__dev-dm-64-e11-foreign.keep >> logs/swap133-strict.log 2>&1 || exit 1
  python3 swap133.py --enwik8 "$E8" --split test --mask ../stage131/data/strict/test-copies.npy --foreign $F \
    --keep ../stage124/data/models/enwik8__rotate124-foreign-s256-depth2-dm-256-e33.keep \
    >> logs/swap133-strict.log 2>&1 || exit 1
done
echo "strict133 done" >> logs/swap133-strict.log
