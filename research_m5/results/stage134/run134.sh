#!/bin/bash
# Stage 134: the tables at every size (five processes, one order each), then the cells read with them (three sizes at
# a time), then the rule.  MX_ENWIK8, MX_ENWIK9 and MX_MORE are the paths of enwik8, enwik9 and the cleaned new pages.
cd "$(dirname "$0")"
E8=${MX_ENWIK8:?the path of enwik8}
E9=${MX_ENWIK9:?the path of enwik9}
MORE=${MX_MORE:?the path of the cleaned new pages of stage 131}
export OMP_NUM_THREADS=1
mkdir -p logs/parts data
if ! [ -e data/tables/done ]; then
  for k in 8 12 16 24 32; do
    python3 build134.py --enwik8 "$E8" --enwik9 "$E9" --more "$MORE" --out data/tables --orders $k \
      --sizes 45 90 270 900 1800 2700 4500 > logs/build134-$k.log 2>&1 &
  done
  wait
  for k in 8 12 16 24 32; do grep -q "build134 done" logs/build134-$k.log || exit 1; done
  touch data/tables/done
fi
one() {  # one size: the standard test, then valid
  local n=$(basename $1)
  python3 ../stage133/swap133.py --enwik8 "$E8" --split test --mask ../stage131/data/test-copies.npy --foreign $1 \
    --keep ../stage124/data/models/enwik8__rotate124-foreign-s256-depth2-dm-256-e33.keep \
    > logs/parts/test-$n.log 2>&1 || return 1
  python3 ../stage133/swap133.py --enwik8 "$E8" --split valid --mask ../stage131/data/valid-copies.npy --foreign $1 \
    --keep ../stage123/data/models/enwik8__dev-dm-256-e11-foreign.keep \
    ../stage125/data/models/enwik8__dev-dm-64-e11-foreign.keep > logs/parts/valid-$n.log 2>&1 || return 1
}
SIZES=(data/tables/size-*)
for j in 0 1 2; do
  ( i=$j; while [ $i -lt ${#SIZES[@]} ]; do one ${SIZES[$i]} || exit 1; i=$((i + 3)); done ) &
done
wait
cat logs/parts/test-size-*.log > logs/swap134-test.log
cat logs/parts/valid-size-*.log > logs/swap134-valid.log
python3 decide134.py | tee logs/decision.txt
