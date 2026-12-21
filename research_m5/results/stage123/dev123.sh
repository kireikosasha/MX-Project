#!/bin/bash
# Stage 123: the cell of stage 116 with the foreign memory, dm-256, 11 epochs, seeds 0 and 1, one after another
# (two at once do not fit in memory).  One epoch per run of rotate123.py, so a restart goes on from the last epoch.
E8=${MX_ENWIK8:?}
cd "$(dirname "$0")"
mkdir -p logs/dev data/models
one() {
  local name=dev-dm-256-e11-foreign
  [ "$1" = 0 ] || name=$name-seed$1
  local log=logs/dev/enwik8__$name.log
  until grep -q RESULT "$log" 2>/dev/null; do
    OMP_NUM_THREADS=4 python3 rotate123.py --depth 2 --size 256 --hidden 256 --seed $1 --no-test --enwik8 $E8 \
      --test standard --epochs 11 --cache ../stage114/data/cache-standard --foreign data/cache-foreign \
      --mask data/valid-copies.npy --point data/models/enwik8__$name.point --keep data/models/enwik8__$name.keep \
      >> "$log" 2>&1 || return 1
  done
}
one 0 && one 1 && python3 decide123.py | tee logs/dev/decision.txt
