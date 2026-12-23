#!/bin/bash
# Stage 144: pointers that see more, taught in the school of stage 142 on kept states of the cell.
#   MX_ENWIK8=/path/to/enwik8 bash run144.sh
# Needs the school of stage 142 (../stage142/data: school8, cache-school, tables/size-08115, school-probes.jsonl), the
# question text of stage 139 with its memory and tables, the memory of enwik8 and its foreign tables.
E8=${MX_ENWIK8:?set MX_ENWIK8 to the path of enwik8}
cd "$(dirname "$0")" || exit 1
mkdir -p data/states data/heads data/ll logs
KEEP=../stage124/data/models/enwik8__rotate124-foreign-s256-depth2-dm-256-e33.keep
MEM=../stage114/data/cache-standard
LIB=../stage123/data/cache-foreign
Q=../stage139/data
SCH=../stage142/data

# the cell reads each text once
export OMP_NUM_THREADS=4
states() {  # states NAME ARGS...
  local name=$1
  shift
  python3 states144.py --keep $KEEP --out data/states/$name "$@" >> logs/states144.log 2>&1
}
states school --text $SCH/school8 --cache $SCH/cache-school --foreign $SCH/tables/size-08115 --split test || exit 1
states dev --text $SCH/school8 --cache $SCH/cache-school --foreign $SCH/tables/size-08115 --split valid || exit 1
states plain --text "$E8" --cache $MEM --foreign $LIB --piece 24 --size 8 || exit 1
states facts-test --text $Q/facts8 --cache $Q/cache-facts --foreign $Q/tables/size-08115 --split test || exit 1
states facts-valid --text $Q/facts8 --cache $Q/cache-facts --foreign $Q/tables/size-08115 --split valid || exit 1
states enwik8-test --text "$E8" --cache $MEM --foreign $LIB --split test || exit 1

# four pointers taught at once, a thread each
export OMP_NUM_THREADS=1
teach() {  # teach NAME ARGS...
  local name=$1
  shift
  grep -q "POINT144 teach done" logs/teach144-$name.log 2>/dev/null && return 0
  python3 point144.py teach --school data/states/school --dev data/states/dev --probes $SCH/school-probes.jsonl \
    --plain data/states/plain --head data/heads/$name.pt "$@" > logs/teach144-$name.log 2>&1
}
teach base &
teach wide --mid 256 --dim 128 &
teach prev4 --prev 4 &
teach prev4-wide --prev 4 --mid 256 --dim 128 &
wait
for name in base wide prev4 prev4-wide; do
  grep -q "POINT144 teach done" logs/teach144-$name.log || exit 1
done
python3 decide144.py --choose > logs/choice.txt || exit 1

# every pointer reads the questions of stage 139 and the test of enwik8 (four readings at a time)
reading() {  # reading NAME TEXT
  grep -q "POINT144 .* reads " logs/read144-$1-$2.log 2>/dev/null && return 0
  python3 point144.py read --states data/states/$2 --head data/heads/$1.pt --out data/ll/$1.$2.npy \
    > logs/read144-$1-$2.log 2>&1
}
for text in facts-test enwik8-test facts-valid; do
  for name in base wide prev4 prev4-wide; do
    reading $name $text &
  done
  wait
done
for text in facts-test enwik8-test facts-valid; do
  for name in base wide prev4 prev4-wide; do
    grep -q "POINT144 .* reads " logs/read144-$name-$text.log || exit 1
  done
done
python3 decide144.py --split valid > logs/decision-valid.txt || exit 1
python3 decide144.py | tee logs/decision.txt
