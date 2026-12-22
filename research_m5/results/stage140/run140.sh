#!/bin/bash
# Stage 140 (named in README before the runs): a third language.  elwik8 and elwik9 are the first 10^8 and 10^9 bytes of
# a Greek Wikipedia dump (text140.py).  The memory of elwik8 (stage136/prepare136.py), the foreign tables of elwik9
# beyond its first 100 MB (stage123/build123.py) and the masks of long copies are counted; the kept cells taught on
# English, on Russian and on both read the Greek valid and test as they are (stage136/read136.py); then more140.py
# teaches on elwik8 a cell from scratch (N, 11 epochs), the cell of two languages (M+, 11 epochs; the English valid is
# read after every epoch) and the Russian cell (R+, the first 3 epochs); the kept N and M+ read the Greek test, M+ the
# English valid; then the rules (decide140.py).  A step that is done is not done again.
E8=${MX_ENWIK8:?set MX_ENWIK8 to the path of enwik8}
HEAD=${MX_ELHEAD:?set MX_ELHEAD to the first 400 MB of the Greek dump}
EL=${MX_EL:?set MX_EL to a folder for elwik8 and elwik9}
cd "$(dirname "$0")" || exit 1
mkdir -p logs data/models data/foreign-el
EN=../stage123/data/models/enwik8__dev-dm-256-e11-foreign.keep
EN1=../stage123/data/models/enwik8__dev-dm-256-e11-foreign-seed1.keep
RU=../stage136/data/models/ruwik8__dev-dm-256-e11-foreign.keep
MIX=../stage137/data/models/mix__dev-dm-256-e22-foreign.keep
for k in $EN $EN1 $RU $MIX; do
  [ -s $k ] || { echo "no kept cell $k"; exit 1; }
done
[ -s "$EL/elwik8" ] && [ -s "$EL/elwik9" ] || python3 -I text140.py --head "$HEAD" --out "$EL" --name elwik \
  > logs/text140.log 2>&1 || exit 1
grep -q "^ready" logs/prepare140.log 2>/dev/null || grep -q " ready: " logs/prepare140.log 2>/dev/null || \
  OMP_NUM_THREADS=4 python3 ../stage136/prepare136.py --text "$EL/elwik8" --pairs-from $EN --cache data/cache-el \
    > logs/prepare140.log 2>&1 || exit 1
built() { grep -q "build123 order $1: .* keys" logs/build-$1.log 2>/dev/null; }
build() {  # build ORDER
  built $1 && return 0
  OMP_NUM_THREADS=1 python3 ../stage123/build123.py --enwik8 "$EL/elwik8" --enwik9 "$EL/elwik9" --order $1 \
    --out data/foreign-el > logs/build-$1.log 2>&1
}
pair() {  # pair A B: two orders at a time, B started when A has its asked contexts (or has ended)
  build $1 & local p=$!
  sleep 5
  until grep -q "contexts asked by enwik8" logs/build-$1.log 2>/dev/null || ! kill -0 $p 2>/dev/null; do sleep 10; done
  build $2 & local q=$!
  wait $p
  wait $q
}
pair 32 24
pair 16 8
build 12
for k in 32 24 16 8 12; do  # whatever was killed is counted again, alone
  build $k || exit 1
done
[ -s data/valid-copies.npy ] || OMP_NUM_THREADS=1 python3 ../stage123/mask123.py --enwik8 "$EL/elwik8" \
  --enwik9 "$EL/elwik9" --out data/valid-copies.npy > logs/mask-valid.log 2>&1 || exit 1
[ -s data/test-copies.npy ] || OMP_NUM_THREADS=1 python3 ../stage124/mask124.py --enwik8 "$EL/elwik8" \
  --enwik9 "$EL/elwik9" --out data/test-copies.npy > logs/mask-test.log 2>&1 || exit 1
reading() {  # reading LOG LINES TEXT SPLIT CACHE FOREIGN MASK KEEPS...: done once
  local log=$1 lines=$2 text=$3 split=$4 mem=$5 foreign=$6 mask=$7
  shift 7
  [ "$(grep -c READ136 "$log" 2>/dev/null)" = "$lines" ] && return 0
  OMP_NUM_THREADS=4 python3 ../stage136/read136.py --text "$text" --split $split --cache $mem --foreign $foreign \
    --mask $mask --keep "$@" > "$log" 2>&1
}
GREEK="data/cache-el data/foreign-el"
reading logs/read140-el-valid.log 4 "$EL/elwik8" valid $GREEK data/valid-copies.npy $EN $EN1 $RU $MIX || exit 1
reading logs/read140-el-test.log 4 "$EL/elwik8" test $GREEK data/test-copies.npy $EN $EN1 $RU $MIX || exit 1
teach() {  # teach NAME EPOCHS ARGS...: a run of more140.py with the schedule of 11 epochs, one epoch per run of the
  local name=$1 want=$2  # program, until EPOCHS of them are done
  shift 2
  local log=logs/elwik8__$name.log n
  while :; do
    grep -q RESULT "$log" 2>/dev/null && return 0
    n=$(grep -c "^epoch [1-9][0-9]*  valid of" "$log" 2>/dev/null)
    [ "${n:-0}" -ge "$want" ] && return 0
    OMP_NUM_THREADS=4 python3 more140.py --pairs-from $EN "$@" --depth 2 --size 256 --hidden 256 --epochs 11 \
      --seed 0 --point data/models/elwik8__$name.point --keep data/models/elwik8__$name.keep >> "$log" 2>&1 || return 1
  done
}
teach native-dm-256-e11 11 --text "$EL/elwik8" --cache data/cache-el --foreign data/foreign-el \
  --mask data/valid-copies.npy || exit 1
teach from-mix-dm-256-e11 11 --init $MIX --text "$EL/elwik8" "$E8" --teach 0 \
  --cache data/cache-el ../stage114/data/cache-standard --foreign data/foreign-el ../stage123/data/cache-foreign \
  --mask data/valid-copies.npy ../stage123/data/valid-copies.npy || exit 1
teach from-ru-dm-256-e11 3 --init $RU --text "$EL/elwik8" --cache data/cache-el --foreign data/foreign-el \
  --mask data/valid-copies.npy || exit 1
NATIVE=data/models/elwik8__native-dm-256-e11.keep
MORE=data/models/elwik8__from-mix-dm-256-e11.keep
reading logs/read140-el-final-valid.log 2 "$EL/elwik8" valid $GREEK data/valid-copies.npy $NATIVE $MORE || exit 1
reading logs/read140-el-final-test.log 2 "$EL/elwik8" test $GREEK data/test-copies.npy $NATIVE $MORE || exit 1
reading logs/read140-en-valid.log 2 "$E8" valid ../stage114/data/cache-standard ../stage123/data/cache-foreign \
  ../stage123/data/valid-copies.npy $MIX $MORE || exit 1
python3 decide140.py | tee logs/decision.txt
