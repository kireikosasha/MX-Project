#!/bin/bash
# Stage 124 (named in README before the runs): the cell of stage 123 with the encyclopedia, dm-256, reads the 88 MB three
# times (33 epochs) and is read on the standard test; then the control, the same cell without it (rotate116.py --slow 2,
# as the "bytes" cell of stage 116), the same 33 epochs and seed; then the control on the test without the long copies
# (eval124.py) and the rules (decide124.py).  One after another: two at once do not fit in memory.
E8=${MX_ENWIK8:?set MX_ENWIK8 to the path of enwik8}
E9=${MX_ENWIK9:?set MX_ENWIK9 to the path of enwik9}
cd "$(dirname "$0")"
mkdir -p logs data/models
[ -s data/test-copies.npy ] || python3 mask124.py --enwik8 "$E8" --enwik9 "$E9" --out data/test-copies.npy \
  >> logs/mask124.log 2>&1 || exit 1
name=enwik8__rotate124-foreign-s256-depth2-dm-256-e33
until grep -q RESULT "logs/$name.log" 2>/dev/null; do
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python3 rotate124.py --depth 2 --size 256 --hidden 256 --seed 0 --enwik8 "$E8" \
    --test standard --epochs 33 --cache ../stage114/data/cache-standard --foreign ../stage123/data/cache-foreign \
    --mask ../stage123/data/valid-copies.npy --test-mask data/test-copies.npy --point "data/models/$name.point" \
    --keep "data/models/$name.keep" >> "logs/$name.log" 2>&1 || exit 1
done
name=enwik8__control124-bytes-s256-dm-256-e33
until grep -q RESULT "logs/$name.log" 2>/dev/null; do
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python3 ../stage116/rotate116.py --slow 2 --size 256 --hidden 256 --seed 0 \
    --enwik8 "$E8" --test standard --epochs 33 --cache ../stage114/data/cache-standard \
    --point "data/models/$name.point" --keep "data/models/$name.keep" >> "logs/$name.log" 2>&1 || exit 1
done
grep -q EVAL124 logs/eval124.log 2>/dev/null || OMP_NUM_THREADS=4 python3 eval124.py --enwik8 "$E8" \
  --mask data/test-copies.npy --keep "data/models/$name.keep" >> logs/eval124.log 2>&1 || exit 1
python3 decide124.py | tee logs/decision.txt
