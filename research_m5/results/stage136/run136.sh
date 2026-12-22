#!/bin/bash
# Stage 136 (named in README before the runs): a reader taught on English reads Russian.  ruwik8 and ruwik9 are the
# first 10^8 and 10^9 bytes of a Russian Wikipedia dump (text136.py).  The memory of ruwik8 (prepare136.py), the foreign
# tables of ruwik9 beyond its first 100 MB (stage123/build123.py, unchanged) and the masks of long copies
# (stage123/mask123.py, stage124/mask124.py) are counted; the kept cells taught on enwik8 read the Russian valid and
# test as they are (read136.py); two cells are taught on ruwik8 by the unchanged programs (teach136.py: dm-256 with the
# foreign memory and without it, 11 epochs, seed 0, valid only) and read the English valid; then the rules
# (decide136.py).  A step that is done is not done again.
E8=${MX_ENWIK8:?set MX_ENWIK8 to the path of enwik8}
HEAD=${MX_RUHEAD:?set MX_RUHEAD to the first 340 MB of the Russian dump}
RU=${MX_RU:?set MX_RU to a folder for ruwik8 and ruwik9}
cd "$(dirname "$0")"
mkdir -p logs data/models data/foreign-ru
EN=../stage123/data/models/enwik8__dev-dm-256-e11-foreign.keep
ENGLISH="$EN ../stage123/data/models/enwik8__dev-dm-256-e11-foreign-seed1.keep
  ../stage124/data/models/enwik8__rotate124-foreign-s256-depth2-dm-256-e33.keep
  ../stage125/data/models/enwik8__dev-dm-64-e11-foreign.keep
  ../stage116/data/models/enwik8__dev-dm-256-e11-bytes.keep"
NATIVE="data/models/ruwik8__dev-dm-256-e11-foreign.keep data/models/ruwik8__dev-dm-256-e11-bytes.keep"
[ -s "$RU/ruwik8" ] && [ -s "$RU/ruwik9" ] || python3 -I text136.py --head "$HEAD" --out "$RU" > logs/text136.log 2>&1 || exit 1
grep -q "^ready" logs/prepare136.log 2>/dev/null || grep -q " ready: " logs/prepare136.log 2>/dev/null || \
  OMP_NUM_THREADS=4 python3 prepare136.py --text "$RU/ruwik8" --pairs-from $EN --cache data/cache-ru \
    > logs/prepare136.log 2>&1 || exit 1
built() { grep -q "build123 order $1: .* keys" logs/build-$1.log 2>/dev/null; }
build() {  # build ORDER
  built $1 && return 0
  OMP_NUM_THREADS=1 python3 ../stage123/build123.py --enwik8 "$RU/ruwik8" --enwik9 "$RU/ruwik9" --order $1 \
    --out data/foreign-ru > logs/build-$1.log 2>&1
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
[ -s data/valid-copies.npy ] || OMP_NUM_THREADS=1 python3 ../stage123/mask123.py --enwik8 "$RU/ruwik8" \
  --enwik9 "$RU/ruwik9" --out data/valid-copies.npy > logs/mask-valid.log 2>&1 || exit 1
[ -s data/test-copies.npy ] || OMP_NUM_THREADS=1 python3 ../stage124/mask124.py --enwik8 "$RU/ruwik8" \
  --enwik9 "$RU/ruwik9" --out data/test-copies.npy > logs/mask-test.log 2>&1 || exit 1
reading() {  # reading LOG LINES TEXT SPLIT CACHE FOREIGN MASK KEEPS...: done once
  local log=$1 lines=$2 text=$3 split=$4 mem=$5 foreign=$6 mask=$7
  shift 7
  [ "$(grep -c READ136 "$log" 2>/dev/null)" = "$lines" ] && return 0
  OMP_NUM_THREADS=4 python3 read136.py --text "$text" --split $split --cache $mem --foreign $foreign --mask $mask \
    --keep "$@" > "$log" 2>&1
}
reading logs/read136-ru-valid.log 5 "$RU/ruwik8" valid data/cache-ru data/foreign-ru data/valid-copies.npy $ENGLISH || exit 1
reading logs/read136-ru-test.log 5 "$RU/ruwik8" test data/cache-ru data/foreign-ru data/test-copies.npy $ENGLISH || exit 1
one() {  # one NAME KIND ARGS...: a cell taught on ruwik8, one epoch per run of the program
  local name=$1 kind=$2
  shift 2
  local log=logs/ruwik8__$name.log
  until grep -q RESULT "$log" 2>/dev/null; do
    OMP_NUM_THREADS=4 python3 teach136.py $kind --pairs-from $EN --enwik8 "$RU/ruwik8" "$@" --seed 0 --no-test \
      --test standard --epochs 11 --cache data/cache-ru --point data/models/ruwik8__$name.point \
      --keep data/models/ruwik8__$name.keep >> "$log" 2>&1 || return 1
  done
}
one dev-dm-256-e11-foreign foreign --depth 2 --size 256 --hidden 256 --foreign data/foreign-ru \
  --mask data/valid-copies.npy || exit 1
one dev-dm-256-e11-bytes bytes --slow 2 --size 256 --hidden 256 || exit 1
reading logs/read136-ru-native-valid.log 2 "$RU/ruwik8" valid data/cache-ru data/foreign-ru data/valid-copies.npy $NATIVE || exit 1
reading logs/read136-ru-native-test.log 2 "$RU/ruwik8" test data/cache-ru data/foreign-ru data/test-copies.npy $NATIVE || exit 1
reading logs/read136-en-valid.log 4 "$E8" valid ../stage114/data/cache-standard ../stage123/data/cache-foreign \
  ../stage123/data/valid-copies.npy $EN ../stage116/data/models/enwik8__dev-dm-256-e11-bytes.keep $NATIVE || exit 1
python3 decide136.py | tee logs/decision.txt
