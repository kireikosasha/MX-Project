#!/bin/bash
# Stage 174 (named in README before the runs): a fourth language.  hewik8 and hewik9 are the first 10^8 and 10^9
# bytes of a Hebrew Wikipedia dump (stage140/text140.py, unchanged).  The memory of hewik8 (stage136/prepare136.py),
# the foreign tables of hewik9 beyond its first 100 MB (stage123/build123.py) and the masks of long copies are
# counted; the kept cells taught on one language (English, Russian, Greek), on two (English and Russian), on three in
# turn (those two, then Greek) and the two cells of stage 173 read the Hebrew valid and test as they are
# (stage136/read136.py); then stage140/more140.py teaches on hewik8 a cell from scratch (H, 11 epochs), the cell of
# two languages and the cell of three (the first 3 epochs each); the kept H reads the Hebrew valid and test; then the
# rules (decide174.py).  All the programs are those of stage 140, unchanged.  A step that is done is not done again.
HEAD=${MX_HEHEAD:?set MX_HEHEAD to the first 400 MB of the Hebrew dump}
HE=${MX_HE:?set MX_HE to a folder for hewik8 and hewik9}
cd "$(dirname "$0")" || exit 1
mkdir -p logs data/models data/foreign-he
EN=../stage123/data/models/enwik8__dev-dm-256-e11-foreign.keep
EN1=../stage123/data/models/enwik8__dev-dm-256-e11-foreign-seed1.keep
RU=../stage136/data/models/ruwik8__dev-dm-256-e11-foreign.keep
MIX=../stage137/data/models/mix__dev-dm-256-e22-foreign.keep
EL=../stage140/data/models/elwik8__native-dm-256-e11.keep
MIXEL=../stage140/data/models/elwik8__from-mix-dm-256-e11.keep
EN33=../stage124/data/models/enwik8__rotate124-foreign-s256-depth2-dm-256-e33.keep
EL33=../stage173/data/models/elwik8__native-dm-256-e33.keep
for k in $EN $EN1 $RU $MIX $EL $MIXEL $EN33 $EL33; do
  [ -s $k ] || { echo "no kept cell $k"; exit 1; }
done
[ -s "$HE/hewik8" ] && [ -s "$HE/hewik9" ] || python3 -I ../stage140/text140.py --head "$HEAD" --out "$HE" \
  --name hewik > logs/text174.log 2>&1 || exit 1
grep -q "^ready" logs/prepare174.log 2>/dev/null || grep -q " ready: " logs/prepare174.log 2>/dev/null || \
  OMP_NUM_THREADS=4 python3 ../stage136/prepare136.py --text "$HE/hewik8" --pairs-from $EN --cache data/cache-he \
    > logs/prepare174.log 2>&1 || exit 1
built() { grep -q "build123 order $1: .* keys" logs/build-$1.log 2>/dev/null; }
build() {  # build ORDER
  built $1 && return 0
  OMP_NUM_THREADS=1 python3 ../stage123/build123.py --enwik8 "$HE/hewik8" --enwik9 "$HE/hewik9" --order $1 \
    --out data/foreign-he > logs/build-$1.log 2>&1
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
[ -s data/valid-copies.npy ] || OMP_NUM_THREADS=1 python3 ../stage123/mask123.py --enwik8 "$HE/hewik8" \
  --enwik9 "$HE/hewik9" --out data/valid-copies.npy > logs/mask-valid.log 2>&1 || exit 1
[ -s data/test-copies.npy ] || OMP_NUM_THREADS=1 python3 ../stage124/mask124.py --enwik8 "$HE/hewik8" \
  --enwik9 "$HE/hewik9" --out data/test-copies.npy > logs/mask-test.log 2>&1 || exit 1
reading() {  # reading LOG LINES TEXT SPLIT CACHE FOREIGN MASK KEEPS...: done once
  local log=$1 lines=$2 text=$3 split=$4 mem=$5 foreign=$6 mask=$7
  shift 7
  [ "$(grep -c READ136 "$log" 2>/dev/null)" = "$lines" ] && return 0
  OMP_NUM_THREADS=4 python3 ../stage136/read136.py --text "$text" --split $split --cache $mem --foreign $foreign \
    --mask $mask --keep "$@" > "$log" 2>&1
}
HEBREW="data/cache-he data/foreign-he"
ALL="$EN $EN1 $RU $EL $MIX $MIXEL $EN33 $EL33"
reading logs/read174-he-valid.log 8 "$HE/hewik8" valid $HEBREW data/valid-copies.npy $ALL || exit 1
reading logs/read174-he-test.log 8 "$HE/hewik8" test $HEBREW data/test-copies.npy $ALL || exit 1
teach() {  # teach NAME EPOCHS ARGS...: a run of more140.py with the schedule of 11 epochs, one epoch per run of the
  local name=$1 want=$2  # program, until EPOCHS of them are done
  shift 2
  local log=logs/hewik8__$name.log n
  while :; do
    grep -q RESULT "$log" 2>/dev/null && return 0
    n=$(grep -c "^epoch [1-9][0-9]*  valid of" "$log" 2>/dev/null)
    [ "${n:-0}" -ge "$want" ] && return 0
    OMP_NUM_THREADS=4 python3 ../stage140/more140.py --pairs-from $EN "$@" --depth 2 --size 256 --hidden 256 \
      --epochs 11 --seed 0 --point data/models/hewik8__$name.point --keep data/models/hewik8__$name.keep \
      >> "$log" 2>&1 || return 1
  done
}
HERE="--text $HE/hewik8 --cache data/cache-he --foreign data/foreign-he --mask data/valid-copies.npy"
teach from-mix-dm-256-e11 3 --init $MIX $HERE || exit 1
teach from-mixel-dm-256-e11 3 --init $MIXEL $HERE || exit 1
teach native-dm-256-e11 11 $HERE || exit 1
NATIVE=data/models/hewik8__native-dm-256-e11.keep
reading logs/read174-he-final-valid.log 1 "$HE/hewik8" valid $HEBREW data/valid-copies.npy $NATIVE || exit 1
reading logs/read174-he-final-test.log 1 "$HE/hewik8" test $HEBREW data/test-copies.npy $NATIVE || exit 1
python3 decide174.py | tee logs/decision.txt
