#!/bin/bash
# Stage 173 (named in README before the runs): what in the gain of the third language (stage 140) comes from the
# languages and what from the number of steps.  The English cell of 33 epochs (stage 124: the 88 MB of enwik8 three
# times) reads the Greek valid and test as it is (stage136/read136.py, unchanged); then stage140/more140.py
# (unchanged) teaches on elwik8 a cell from scratch for 33 epochs (N33: the 88 MB three times with the schedule of
# 33 epochs, as stage 124 teaches English); the kept N33 reads the Greek valid and test; then the rules
# (decide173.py).  The Greek text, memory, tables and masks are those of stage 140.  A step that is done is not done
# again.
EL=${MX_EL:?set MX_EL to the folder of elwik8}
cd "$(dirname "$0")" || exit 1
mkdir -p logs data/models
D=../stage140/data
EN=../stage123/data/models/enwik8__dev-dm-256-e11-foreign.keep
E33=../stage124/data/models/enwik8__rotate124-foreign-s256-depth2-dm-256-e33.keep
for k in $EN $E33; do
  [ -s $k ] || { echo "no kept cell $k"; exit 1; }
done
for d in $D/cache-el $D/foreign-el; do
  [ -d $d ] || { echo "no folder $d"; exit 1; }
done
[ -s $D/valid-copies.npy ] && [ -s $D/test-copies.npy ] && [ -s "$EL/elwik8" ] || { echo "no masks or no text"; exit 1; }
reading() {  # reading LOG LINES TEXT SPLIT CACHE FOREIGN MASK KEEPS...: done once
  local log=$1 lines=$2 text=$3 split=$4 mem=$5 foreign=$6 mask=$7
  shift 7
  [ "$(grep -c READ136 "$log" 2>/dev/null)" = "$lines" ] && return 0
  OMP_NUM_THREADS=4 python3 ../stage136/read136.py --text "$text" --split $split --cache $mem --foreign $foreign \
    --mask $mask --keep "$@" > "$log" 2>&1
}
GREEK="$D/cache-el $D/foreign-el"
reading logs/read173-el-valid.log 1 "$EL/elwik8" valid $GREEK $D/valid-copies.npy $E33 || exit 1
reading logs/read173-el-test.log 1 "$EL/elwik8" test $GREEK $D/test-copies.npy $E33 || exit 1
teach() {  # teach NAME EPOCHS ARGS...: a run of more140.py with the schedule of EPOCHS epochs, one epoch per run of
  local name=$1 want=$2  # the program, until all of them are done
  shift 2
  local log=logs/elwik8__$name.log n
  while :; do
    grep -q RESULT "$log" 2>/dev/null && return 0
    n=$(grep -c "^epoch [1-9][0-9]*  valid of" "$log" 2>/dev/null)
    [ "${n:-0}" -ge "$want" ] && return 0
    OMP_NUM_THREADS=4 python3 ../stage140/more140.py --pairs-from $EN "$@" --depth 2 --size 256 --hidden 256 \
      --epochs $want --seed 0 --point data/models/elwik8__$name.point --keep data/models/elwik8__$name.keep \
      >> "$log" 2>&1 || return 1
  done
}
teach native-dm-256-e33 33 --text "$EL/elwik8" --cache $D/cache-el --foreign $D/foreign-el \
  --mask $D/valid-copies.npy || exit 1
N33=data/models/elwik8__native-dm-256-e33.keep
reading logs/read173-el-final-valid.log 1 "$EL/elwik8" valid $GREEK $D/valid-copies.npy $N33 || exit 1
reading logs/read173-el-final-test.log 1 "$EL/elwik8" test $GREEK $D/test-copies.npy $N33 || exit 1
python3 decide173.py | tee logs/decision.txt
