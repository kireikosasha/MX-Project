#!/bin/bash
# Stage 164: a school where the place of a question says nothing.  Two second readers of the form of stage 155 on
# the first reading whole-6, each taught on one text with the library of 900 MB: asis -- the school text 1 as it
# is; shuf -- the same pages with the questions of every page in a random order (text164.py).  The epoch is chosen
# by the dev half of the questions that stand alone on their pages (alone8 of stage 162); both read the questions
# alone (the rule) and the pages of find8 of stage 156, where the questions stand as in the school.  The steps can
# be repeated: what is done is not done again.
#
#   MX_ENWIK8   the path of enwik8
#   MX_ENWIK9   the path of enwik9
#   MX_MEMORY   the memory of the 90 MB of enwik8 (cache-standard of stage 114)
E8=${MX_ENWIK8:?the path of enwik8}
E9=${MX_ENWIK9:?the path of enwik9}
MEM=${MX_MEMORY:?the memory of enwik8}
cd "$(dirname "$0")" || exit 1
R=..
M5=../..
KEEP=$M5/colab/cells/enwik8__rotate124-foreign-s256-depth2-dm-256-e33.keep
FIRST=$M5/colab/pointers/whole-6.pt
COUNTS=$R/stage146/data/word-counts.npz
SCHOOL=$R/stage145/data/school8
PROBES=$R/stage145/data/school-probes.jsonl
FIND=$R/stage156/data
ALONE=$R/stage162/data
PLAIN=$R/stage144/data/states/plain
DATA=data
LOGS=logs
FOREIGN=$DATA/tables/size-00900
for f in "$E8" "$E9" "$MEM/meta.json" "$KEEP" "$FIRST" "$COUNTS" "$SCHOOL" "$PROBES" "$FIND/find-probes.jsonl" \
         "$R/stage155/data/heads/three.pt" "$R/stage158/data/ll/three.find.npy" "$FIND/ll/five.find.npy" \
         "$FIND/ll/whole-6.find.npy" "$ALONE/alone-probes.jsonl" "$ALONE/ll/five.alone.npy"; do
  [ -s "$f" ] || { echo "$f is not there"; exit 1; }
done
for s in $PLAIN $FIND/states/find $ALONE/states/alone; do
  [ -e $s/done ] || { echo "the kept states $s are not there"; exit 1; }
done
mkdir -p $DATA/ll $DATA/states $DATA/cache $DATA/heads $LOGS || exit 1
say() { echo "$(date -u +%H:%M:%S) $*"; }
free_gb() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }

grep -q "^alone-dev-probes.jsonl: " $LOGS/text164.log 2>/dev/null && [ -s $DATA/shuf8 ] || python3 -I text164.py \
  --school "$SCHOOL" --probes "$PROBES" --alone "$ALONE/alone-probes.jsonl" --out $DATA > $LOGS/text164.log 2>&1 \
  || { echo "text164.py failed: $LOGS/text164.log"; exit 1; }
say "the text is made"

build() {  # build ORDER...
  grep -q "library133 done\|library133 stopped" $LOGS/tables-$1.log 2>/dev/null && return 0
  OMP_NUM_THREADS=1 python3 $R/stage153/tables153.py --also $DATA/shuf8 "$SCHOOL" -- --enwik8 "$E8" --enwik9 "$E9" \
    --out $DATA/tables --orders "$@" > $LOGS/tables-$1.log 2>&1
}
states() {  # states NAME TEXT
  [ -e $DATA/states/$1/done ] && return 0
  OMP_NUM_THREADS=4 python3 $R/stage139/prepare139.py --text "$2" --enwik8 "$E8" --source "$MEM" \
    --pairs-from "$KEEP" --cache $DATA/cache-$1 > $LOGS/prepare-$1.log 2>&1 \
    || { echo "prepare139.py failed: $LOGS/prepare-$1.log"; return 1; }
  OMP_NUM_THREADS=4 python3 $R/stage144/states144.py --keep "$KEEP" --out $DATA/states/$1 --text "$2" \
    --cache $DATA/cache-$1 --foreign $FOREIGN --split test > $LOGS/states-$1.log 2>&1
  [ -e $DATA/states/$1/done ] || { echo "states144.py failed: $LOGS/states-$1.log"; return 1; }
  python3 -c 'import os, shutil, sys
path = os.path.abspath(sys.argv[1])
assert os.path.basename(path) in ("cache-shuf", "cache-asis") and os.path.isdir(path)
shutil.rmtree(path)' $DATA/cache-$1
  say "$1: the states of the cell are kept: $(grep STATES144 $LOGS/states-$1.log | cut -c1-120)"
}
if ! [ -e $DATA/states/shuf/done ] || ! [ -e $DATA/states/asis/done ]; then
  if ! [ -e $DATA/tables/done ]; then
    if [ "$(free_gb)" -ge 12 ]; then
      build 32 24 16 &
      p1=$!
      build 12 &
      p2=$!
      build 8 &
      p3=$!
      wait $p1 $p2 $p3
      GROUPS_OF="32 12 8"
    else
      build 32 24 16
      build 12 8
      GROUPS_OF="32 12"
    fi
    for g in $GROUPS_OF; do
      grep -q "library133 done\|library133 stopped" $LOGS/tables-$g.log || { echo "the tables failed: $LOGS/tables-$g.log"; exit 1; }
    done
    for k in 8 12 16 24 32; do
      [ -s $FOREIGN/order-$k.pair.npy ] || { echo "no table of order $k in $FOREIGN"; exit 1; }
    done
    touch $DATA/tables/done
  fi
  say "the tables of the library: $(cat $FOREIGN/bytes.txt) bytes of enwik9 counted"
  states shuf $DATA/shuf8 || exit 1
  states asis "$SCHOOL" || exit 1
  # the tables are not needed any more: the disk is short
  python3 -c 'import os, shutil, sys
path = os.path.abspath(sys.argv[1])
assert path.endswith("/stage164/data/tables") and os.path.isdir(path)
shutil.rmtree(path)' $DATA/tables
fi

collect() {  # collect TEXT STATES [--share S]
  local text=$1 states=$2
  shift 2
  grep -q "POINT148 collect " $LOGS/collect-$text.log 2>/dev/null && [ -s $DATA/cache/$text.npz ] && return 0
  OMP_NUM_THREADS=1 python3 $R/stage148/point148.py collect --first $FIRST --counts $COUNTS --states $states \
    --out $DATA/cache/$text.npz "$@" > $LOGS/collect-$text.log 2>&1
  grep -q "POINT148 collect " $LOGS/collect-$text.log
}
collect shuf $DATA/states/shuf &
c1=$!
collect asis $DATA/states/asis &
c2=$!
collect plain $PLAIN --share 0.3 &
c3=$!
wait $c1 $c2 $c3 || true
collect alone $ALONE/states/alone || true
for text in shuf asis plain alone; do
  [ -s $DATA/cache/$text.npz ] || { echo "the first reading of $text is not kept: $LOGS/collect-$text.log"; exit 1; }
done
say "the first readings are kept"

teach() {  # teach NAME: the school is the text of the same name; the epoch is chosen by the questions alone
  grep -q "READER153 teach done" $LOGS/teach-$1.log 2>/dev/null && [ -s $DATA/heads/$1.pt ] && return 0
  OMP_NUM_THREADS=4 python3 $R/stage155/reader155.py --first $FIRST --counts $COUNTS \
    --school $DATA/states/$1 --school-cache $DATA/cache/$1.npz \
    --plain $PLAIN --plain-cache $DATA/cache/plain.npz --dev $ALONE/states/alone --dev-cache $DATA/cache/alone.npz \
    --probes $DATA/alone-dev-probes.jsonl --out $DATA/heads/$1.pt --hidden 128 --attend 0 --epochs 6 --device cpu \
    > $LOGS/teach-$1.log 2>&1
  grep -q "READER153 teach done" $LOGS/teach-$1.log
}
for name in asis shuf; do
  teach $name || { echo "the teaching failed: $LOGS/teach-$name.log"; exit 1; }
  say "$name is taught: $(grep "teach done" $LOGS/teach-$name.log | cut -c1-160)"
done

read2() {  # read2 NAME TEXT STATES
  grep -q "POINT148 .* reads " $LOGS/read-$1-$2.log 2>/dev/null && [ -s $DATA/ll/$1.$2.npy ] && return 0
  OMP_NUM_THREADS=1 python3 $R/stage148/point148.py read --first $FIRST --again $DATA/heads/$1.pt \
    --counts $COUNTS --states $3 --out $DATA/ll/$1.$2.npy > $LOGS/read-$1-$2.log 2>&1
  grep -q "POINT148 .* reads " $LOGS/read-$1-$2.log
}
read2 asis alone $ALONE/states/alone &
r1=$!
read2 shuf alone $ALONE/states/alone &
r2=$!
read2 asis find $FIND/states/find &
r3=$!
read2 shuf find $FIND/states/find &
r4=$!
wait $r1 $r2 $r3 $r4 || true
for pair in asis.alone shuf.alone asis.find shuf.find; do
  [ -s $DATA/ll/$pair.npy ] || { echo "the reading failed: $pair"; exit 1; }
done
if ! grep -q "POINT146 .* reads " $LOGS/read-whole-6-alone.log 2>/dev/null || ! [ -s $DATA/ll/whole-6.alone.npy ]; then
  OMP_NUM_THREADS=4 python3 $R/stage146/point146.py read --counts $COUNTS --states $ALONE/states/alone \
    --head $FIRST --out $DATA/ll/whole-6.alone.npy > $LOGS/read-whole-6-alone.log 2>&1
fi
[ -s $DATA/ll/whole-6.alone.npy ] || { echo "the first reading failed: $LOGS/read-whole-6-alone.log"; exit 1; }
say "the real questions are read"

OMP_NUM_THREADS=4 python3 decide164.py --part dev > $LOGS/decision-dev.txt 2> $LOGS/decision-dev.err \
  || { echo "decide164.py failed: $LOGS/decision-dev.err"; exit 1; }
OMP_NUM_THREADS=4 python3 decide164.py > $LOGS/decision.txt 2> $LOGS/decision.err \
  || { echo "decide164.py failed: $LOGS/decision.err"; exit 1; }
cat $LOGS/decision.txt
say "run164 done"
