#!/bin/bash
# Stage 137: one dm-256 reader taught on enwik8 and ruwik8 in turn (22 epochs, each text read once, as the native
# cells read theirs), then read on both valid texts next to the native cells of stages 123 and 136.
# Needs the memory and the foreign tables of stage 136 (data/cache-ru, data/foreign-ru).
cd "$(dirname "$0")" || exit 1
E8=${MX_ENWIK8:?the path of enwik8}
RU=${MX_RU:?the folder with ruwik8}
EN=../stage123/data/models/enwik8__dev-dm-256-e11-foreign.keep
NATIVE=../stage136/data/models/ruwik8__dev-dm-256-e11-foreign.keep
NAME=mix__dev-dm-256-e22-foreign
mkdir -p logs data/models
[ -s $NATIVE ] || { echo "no native Russian cell of stage 136"; exit 1; }
until grep -q RESULT logs/$NAME.log 2>/dev/null; do
  OMP_NUM_THREADS=4 python3 mix137.py --pairs-from $EN --text "$E8" "$RU/ruwik8" \
    --cache ../stage114/data/cache-standard ../stage136/data/cache-ru \
    --foreign ../stage123/data/cache-foreign ../stage136/data/foreign-ru \
    --mask ../stage123/data/valid-copies.npy ../stage136/data/valid-copies.npy \
    --depth 2 --size 256 --hidden 256 --epochs 22 --seed 0 \
    --point data/models/$NAME.point --keep data/models/$NAME.keep >> logs/$NAME.log 2>&1 || exit 1
done
reading() {  # reading LOG LINES TEXT SPLIT CACHE FOREIGN MASK KEEPS...: done once
  local log=$1 lines=$2 text=$3 split=$4 mem=$5 foreign=$6 mask=$7
  shift 7
  [ "$(grep -c READ136 "$log" 2>/dev/null)" = "$lines" ] && return 0
  OMP_NUM_THREADS=4 python3 ../stage136/read136.py --text "$text" --split $split --cache $mem --foreign $foreign \
    --mask $mask --keep "$@" > "$log" 2>&1
}
M=data/models/$NAME.keep
reading logs/read137-en-valid.log 2 "$E8" valid ../stage114/data/cache-standard ../stage123/data/cache-foreign \
  ../stage123/data/valid-copies.npy $M $EN || exit 1
reading logs/read137-ru-valid.log 2 "$RU/ruwik8" valid ../stage136/data/cache-ru ../stage136/data/foreign-ru \
  ../stage136/data/valid-copies.npy $M $NATIVE || exit 1
reading logs/read137-ru-test.log 2 "$RU/ruwik8" test ../stage136/data/cache-ru ../stage136/data/foreign-ru \
  ../stage136/data/test-copies.npy $M $NATIVE || exit 1
python3 decide137.py | tee logs/decision.txt
