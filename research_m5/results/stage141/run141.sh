#!/bin/bash
# Stage 141: a pointer on top of the frozen cell of stage 124.  Run from anywhere:
#   MX_ENWIK8=/path/to/enwik8 bash run141.sh
# Needs the memory of enwik8 (../stage114/data/cache-standard), its foreign tables (../stage123/data/cache-foreign)
# and the text of the questions of stage 139 with its memory and its tables (../stage139/data).
E8=${MX_ENWIK8:?set MX_ENWIK8 to the path of enwik8}
cd "$(dirname "$0")" || exit 1
mkdir -p data logs
KEEP=../stage124/data/models/enwik8__rotate124-foreign-s256-depth2-dm-256-e33.keep
MEM=../stage114/data/cache-standard
LIB=../stage123/data/cache-foreign
Q=../stage139/data
export OMP_NUM_THREADS=4

# the mixture without the cell: the probabilities of all the bytes that could follow sum to one
python3 check141.py > logs/check141.log 2>&1 || exit 1

if ! grep -q "POINT141 teach done" logs/teach141.log 2>/dev/null; then
  python3 point141.py teach --keep $KEEP --text "$E8" --cache $MEM --foreign $LIB --pieces 0 8 16 \
    --head data/pointer.pt > logs/teach141.log 2>&1 || exit 1
fi

reading() {  # reading LOG ARGS...: done once
  local log=$1
  shift
  grep -q "POINT141 .* reads " "$log" 2>/dev/null && return 0
  python3 point141.py read --keep $KEEP --head data/pointer.pt "$@" > "$log" 2>&1
}

for split in test valid; do
  reading logs/read141-enwik8-$split.log --text "$E8" --split $split --cache $MEM --foreign $LIB \
    --out data/ll-enwik8 || exit 1
  reading logs/read141-facts-$split.log --text $Q/facts8 --split $split --cache $Q/cache-facts \
    --foreign $Q/tables/size-08115 --out data/ll --probes $Q/probes.jsonl || exit 1
done
reading logs/read141-facts-test-00900.log --text $Q/facts8 --split test --cache $Q/cache-facts \
  --foreign $Q/tables/size-00900 --out data/ll --probes $Q/probes.jsonl || exit 1
python3 decide141.py | tee logs/decision.txt
