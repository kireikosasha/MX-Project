#!/bin/bash
# Stage 125: how small the reader can be when the knowledge is in the encyclopedia.  dm-128 and dm-64 (the byte LSTM
# and the second LSTM at every byte, both of that width), with the foreign memory of stage 123 (rotate123.py) and
# without it (bytes of stage 116, rotate116.py), 11 epochs, seed 0, valid only, as on the debug runs of stage 123.
# One run at a time (a run with the foreign memory needs 8-12 GB).  One epoch per run of the script, so a restart goes
# on from the last epoch.
E8=${MX_ENWIK8:?}
cd "$(dirname "$0")"
mkdir -p logs data/models
S123=../stage123
one() {  # one NAME SCRIPT ARGS...
  local name=$1
  shift
  local log=logs/enwik8__$name.log
  until grep -q RESULT "$log" 2>/dev/null; do
    OMP_NUM_THREADS=4 python3 "$@" --seed 0 --no-test --enwik8 $E8 --test standard --epochs 11 \
      --cache ../stage114/data/cache-standard --point data/models/enwik8__$name.point \
      --keep data/models/enwik8__$name.keep >> "$log" 2>&1 || return 1
  done
}
for h in 128 64; do
  one dev-dm-$h-e11-foreign $S123/rotate123.py --depth 2 --size $h --hidden $h --foreign $S123/data/cache-foreign \
    --mask $S123/data/valid-copies.npy || exit 1
  one dev-dm-$h-e11-bytes ../stage116/rotate116.py --slow 2 --size $h --hidden $h || exit 1
done
if ! grep -q "EVAL123 .*dm-64" logs/eval125.log 2>/dev/null; then
  OMP_NUM_THREADS=4 python3 $S123/eval123.py --enwik8 $E8 --mask $S123/data/valid-copies.npy \
    --keep data/models/enwik8__dev-dm-128-e11-bytes.keep data/models/enwik8__dev-dm-64-e11-bytes.keep \
    > logs/eval125.log 2>&1 || exit 1
fi
python3 decide125.py | tee logs/decision.txt
