#!/bin/bash
# Stage 142 (named in README before the run): a school of reading for the pointer of stage 141.  The text of the
# school (text142.py), the features of its two parts from the memory of enwik8 (stage139/prepare139.py, unchanged), the
# tables of the library for the contexts it asks (stage134/build134.py, unchanged, five processes), the pointer is
# taught (school142.py), the text of the questions of stage 139 and the test of enwik8 are read with it
# (stage141/point141.py, unchanged), the rules are applied (decide142.py).
# MX_ENWIK8, MX_ENWIK9, MX_MORE: enwik8, enwik9 and the cleaned new pages of stage 131; MX_LAMA: data.zip of LAMA.
# A step that is done is not done again.
E8=${MX_ENWIK8:?the path of enwik8}
E9=${MX_ENWIK9:?the path of enwik9}
MORE=${MX_MORE:?the path of the cleaned new pages of stage 131}
LAMA=${MX_LAMA:?the path of data.zip of LAMA}
cd "$(dirname "$0")" || exit 1
mkdir -p logs data/ll
MAIN=../stage124/data/models/enwik8__rotate124-foreign-s256-depth2-dm-256-e33.keep
MEM=../stage114/data/cache-standard
LIB=../stage123/data/cache-foreign
Q=../stage139/data
[ -s ../stage141/data/pointer.pt ] || { echo "the pointer of stage 141 is not there"; exit 1; }

grep -q "^school8: " logs/text142.log 2>/dev/null || python3 -I text142.py --lama "$LAMA" --enwik8 "$E8" --enwik9 "$E9" \
  --more "$MORE" --taken $Q/probes.jsonl --out data > logs/text142.log 2>&1 || exit 1
grep -q "ready: " logs/prepare142.log 2>/dev/null || OMP_NUM_THREADS=4 python3 ../stage139/prepare139.py \
  --text data/school8 --enwik8 "$E8" --source $MEM --pairs-from $MAIN --cache data/cache-school \
  > logs/prepare142.log 2>&1 || exit 1
if ! [ -e data/tables/done ]; then
  for k in 8 12 16 24 32; do
    OMP_NUM_THREADS=1 python3 ../stage134/build134.py --enwik8 data/school8 --enwik9 "$E9" --more "$MORE" \
      --out data/tables --orders $k --sizes 900 > logs/build-$k.log 2>&1 &
  done
  wait
  for k in 8 12 16 24 32; do grep -q "build134 done" logs/build-$k.log || exit 1; done
  touch data/tables/done
fi

export OMP_NUM_THREADS=4
if ! grep -q "SCHOOL142 done" logs/school142.log 2>/dev/null; then
  python3 school142.py --keep $MAIN --init ../stage141/data/pointer.pt --school data/school8 \
    --school-cache data/cache-school --school-foreign data/tables/size-08115 --probes data/school-probes.jsonl \
    --plain "$E8" --plain-cache $MEM --plain-foreign $LIB --head data/pointer.pt > logs/school142.log 2>&1 || exit 1
fi

reading() {  # reading LOG ARGS...: done once
  local log=$1
  shift
  grep -q "POINT141 .* reads " "$log" 2>/dev/null && return 0
  python3 ../stage141/point141.py read --keep $MAIN --head data/pointer.pt "$@" > "$log" 2>&1
}

for split in test valid; do
  reading logs/read142-facts-$split.log --text $Q/facts8 --split $split --cache $Q/cache-facts \
    --foreign $Q/tables/size-08115 --out data/ll --probes $Q/probes.jsonl || exit 1
done
reading logs/read142-enwik8-test.log --text "$E8" --split test --cache $MEM --foreign $LIB --out data/ll-enwik8 || exit 1
python3 decide142.py | tee logs/decision.txt
