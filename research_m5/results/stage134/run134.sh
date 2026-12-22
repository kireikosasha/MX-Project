#!/bin/bash
# Stage 134: the cells read with the tables of build134.py at every size.  MX_ENWIK8 is the path of enwik8.
cd "$(dirname "$0")"
E8=${MX_ENWIK8:?the path of enwik8}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
until grep -q "build134 done" logs/build134.log 2>/dev/null; do sleep 30; done
: > logs/swap134-test.log
: > logs/swap134-valid.log
for F in data/tables/size-*; do
  python3 ../stage133/swap133.py --enwik8 "$E8" --split test --mask ../stage131/data/test-copies.npy --foreign $F \
    --keep ../stage124/data/models/enwik8__rotate124-foreign-s256-depth2-dm-256-e33.keep \
    >> logs/swap134-test.log 2>&1 || exit 1
  python3 ../stage133/swap133.py --enwik8 "$E8" --split valid --mask ../stage131/data/valid-copies.npy --foreign $F \
    --keep ../stage123/data/models/enwik8__dev-dm-256-e11-foreign.keep \
    ../stage125/data/models/enwik8__dev-dm-64-e11-foreign.keep >> logs/swap134-valid.log 2>&1 || exit 1
done
python3 decide134.py | tee logs/decision.txt
