#!/bin/bash
# Stage 131 (named in README before the runs): a bigger encyclopedia.  The foreign memory of stage 123 (900 MB of
# enwik9) with the pages of a later dump that enwik9 does not have (extract131.py) counted in addition (build131.py);
# the masks of long copies for the bigger text (mask131.py); then the debug runs of stage 123 (dm-256) and stage 125
# (dm-64) with the bigger memory (rotate123.py, unchanged: 11 epochs, seed 0, valid only), the cells of 900 MB read on
# the new mask (eval131.py) and the rules (decide131.py).
#
# Memory: a build needs about 7 GB while it collects the contexts enwik8 asks for and 2-6 GB after that, so two builds
# never collect at once: the second of a pair starts when the first has its contexts.  (The first start of this script
# ran orders 32 and 24 and the mask together from the beginning; the build of order 24 was killed for memory and was
# started again.)  A build that is running already is waited for, a finished one is skipped.
E8=${MX_ENWIK8:?set MX_ENWIK8 to the path of enwik8}
E9=${MX_ENWIK9:?set MX_ENWIK9 to the path of enwik9}
MORE=${MX_MORE:?set MX_MORE to the pages written by extract131.py}
cd "$(dirname "$0")"
mkdir -p logs data/models data/cache-foreign-big
B=data/cache-foreign-big
S123=../stage123
built() { grep -q "build131 order $1: .* keys" logs/build-$1.log 2>/dev/null; }
running() { pgrep -f "build131.py .*--order $1 " > /dev/null; }
build() {  # build ORDER
  built $1 && return 0
  if running $1; then
    while running $1; do sleep 20; done
    built $1
    return
  fi
  OMP_NUM_THREADS=1 python3 build131.py --enwik8 "$E8" --more "$MORE" --order $1 --base $S123/data/cache-foreign \
    --out $B > logs/build-$1.log 2>&1
}
pair() {  # pair A B: two orders at a time, B started when A has its asked contexts (or has ended)
  build $1 & local p=$!
  sleep 5
  until grep -q "contexts asked by enwik8" logs/build-$1.log 2>/dev/null || ! kill -0 $p 2>/dev/null; do sleep 10; done
  build $2 & local q=$!
  wait $p
  wait $q
}
mask() {
  while pgrep -f "mask131.py " > /dev/null; do sleep 20; done
  grep -q "mask131 done" logs/mask131.log 2>/dev/null && return 0
  OMP_NUM_THREADS=1 python3 mask131.py --enwik8 "$E8" --enwik9 "$E9" --more "$MORE" --out data > logs/mask131.log 2>&1
}
mask & pm=$!
pair 32 24
pair 16 8
build 12
for k in 32 24 16 8 12; do  # whatever was killed is counted again, alone
  build $k || exit 1
done
wait $pm || exit 1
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
