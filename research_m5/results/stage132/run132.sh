#!/bin/bash
# Stage 132 (named in README before the run): the cell of stage 124 (dm-256 with the second LSTM, seed 0, 33 epochs,
# rotate124.py unchanged) with the bigger foreign memory of stage 131 on the standard test; then the two cells of
# stage 124 (with the memory of 900 MB and without any) read on the same places of the test (eval132.py, the mask of
# long copies of the bigger text) and the rules (decide132.py).  One epoch per run of the script, so a restart goes
# on from the last epoch.
E8=${MX_ENWIK8:?set MX_ENWIK8 to the path of enwik8}
cd "$(dirname "$0")"
mkdir -p logs data/models
S124=../stage124
S131=../stage131
name=enwik8__rotate124-big-s256-depth2-dm-256-e33
until grep -q RESULT "logs/$name.log" 2>/dev/null; do
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python3 $S124/rotate124.py --depth 2 --size 256 --hidden 256 --seed 0 \
    --enwik8 "$E8" --test standard --epochs 33 --cache ../stage114/data/cache-standard \
    --foreign $S131/data/cache-foreign-big --mask $S131/data/valid-copies.npy \
    --test-mask $S131/data/test-copies.npy --point "data/models/$name.point" --keep "data/models/$name.keep" \
    >> "logs/$name.log" 2>&1 || exit 1
done
[ "$(grep -c EVAL132 logs/eval132.log 2>/dev/null)" = 2 ] || OMP_NUM_THREADS=4 python3 eval132.py --enwik8 "$E8" \
  --mask $S131/data/test-copies.npy \
  --keep $S124/data/models/enwik8__rotate124-foreign-s256-depth2-dm-256-e33.keep \
         $S124/data/models/enwik8__control124-bytes-s256-dm-256-e33.keep > logs/eval132.log 2>&1 || exit 1
python3 decide132.py | tee logs/decision.txt
