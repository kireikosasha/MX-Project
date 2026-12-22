#!/bin/bash
# Stage 131 (named in README before the runs): a bigger encyclopedia.  The foreign memory of stage 123 (900 MB of
# enwik9) with the pages of a later dump that enwik9 does not have (extract131.py) counted in addition (build131.py);
# the masks of long copies for the bigger text (mask131.py); then the debug runs of stage 123 (dm-256) and stage 125
# (dm-64) with the bigger memory (rotate123.py, unchanged: 11 epochs, seed 0, valid only), the cells of 900 MB read on
# the new mask (eval131.py) and the rules (decide131.py).
E8=${MX_ENWIK8:?set MX_ENWIK8 to the path of enwik8}
E9=${MX_ENWIK9:?set MX_ENWIK9 to the path of enwik9}
MORE=${MX_MORE:?set MX_MORE to the pages written by extract131.py}
cd "$(dirname "$0")"
mkdir -p logs data/models data/cache-foreign-big
B=data/cache-foreign-big
S123=../stage123
build() {  # build ORDER THREADS
  grep -q "^.*build131 order $1: .* keys" logs/build-$1.log 2>/dev/null && return 0
  OMP_NUM_THREADS=$2 python3 build131.py --enwik8 "$E8" --more "$MORE" --order $1 --base $S123/data/cache-foreign \
    --out $B > logs/build-$1.log 2>&1
}
mask() {
  grep -q "mask131 done" logs/mask131.log 2>/dev/null && return 0
  OMP_NUM_THREADS=1 python3 mask131.py --enwik8 "$E8" --enwik9 "$E9" --more "$MORE" --out data > logs/mask131.log 2>&1
}
# the two small orders and the mask together (three single-threaded jobs), the large orders one at a time
build 32 1 & p1=$!
build 24 1 & p2=$!
mask & p3=$!
wait $p1 || exit 1
wait $p2 || exit 1
wait $p3 || exit 1
for k in 16 12 8; do
  build $k 4 || exit 1
done
one() {  # one NAME SIZE
  local name=$1 log=logs/enwik8__$1.log
  until grep -q RESULT "$log" 2>/dev/null; do
    OMP_NUM_THREADS=4 python3 $S123/rotate123.py --depth 2 --size $2 --hidden $2 --foreign $B \
      --mask data/valid-copies.npy --seed 0 --no-test --enwik8 "$E8" --test standard --epochs 11 \
      --cache ../stage114/data/cache-standard --point data/models/enwik8__$name.point \
      --keep data/models/enwik8__$name.keep >> "$log" 2>&1 || return 1
  done
}
one dev-dm-256-e11-big 256 || exit 1
one dev-dm-64-e11-big 64 || exit 1
if ! grep -q "EVAL131 .*dm-64" logs/eval131.log 2>/dev/null; then
  OMP_NUM_THREADS=4 python3 eval131.py --enwik8 "$E8" --mask data/valid-copies.npy \
    --keep $S123/data/models/enwik8__dev-dm-256-e11-foreign.keep \
    ../stage125/data/models/enwik8__dev-dm-64-e11-foreign.keep > logs/eval131.log 2>&1 || exit 1
fi
python3 decide131.py | tee logs/decision.txt
