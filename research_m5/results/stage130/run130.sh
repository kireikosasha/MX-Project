#!/bin/bash
# Stage 130 (named in README before the runs): where the reader stops being enough.  dm-32 and dm-16 (the byte LSTM and
# the second LSTM at every byte, both of that width) with the foreign memory of stage 123 (rotate123.py), and dm-16
# without it (bytes of stage 116, rotate116.py): 11 epochs, seed 0, valid only, as stage 125.  One run at a time.  One
# epoch per run of the script, so a restart goes on from the last epoch.
E8=${MX_ENWIK8:?set MX_ENWIK8 to the path of enwik8}
cd "$(dirname "$0")"
mkdir -p logs data/models
S123=../stage123
one() {  # one NAME SCRIPT ARGS...
  local name=$1
  shift
  local log=logs/enwik8__$name.log
  until grep -q RESULT "$log" 2>/dev/null; do
    OMP_NUM_THREADS=4 python3 "$@" --seed 0 --no-test --enwik8 "$E8" --test standard --epochs 11 \
      --cache ../stage114/data/cache-standard --point data/models/enwik8__$name.point \
      --keep data/models/enwik8__$name.keep >> "$log" 2>&1 || return 1
  done
}
for h in 32 16; do
  one dev-dm-$h-e11-foreign $S123/rotate123.py --depth 2 --size $h --hidden $h --foreign $S123/data/cache-foreign \
    --mask $S123/data/valid-copies.npy || exit 1
done
one dev-dm-16-e11-bytes ../stage116/rotate116.py --slow 2 --size 16 --hidden 16 || exit 1
if ! grep -q "EVAL123 .*dm-16" logs/eval130.log 2>/dev/null; then
  OMP_NUM_THREADS=4 python3 $S123/eval123.py --enwik8 "$E8" --mask $S123/data/valid-copies.npy \
    --keep data/models/enwik8__dev-dm-16-e11-bytes.keep > logs/eval130.log 2>&1 || exit 1
fi
python3 decide130.py | tee logs/decision.txt
