#!/bin/bash
# Stage 161: a page with exercises.  Every question of the test half stands alone on its page, with nothing above it
# and with up to four holes of the same paragraph above it (text161.py; the holes are those of stage 160).  The ready
# device (the cell with the library of 900 MB, the first reading whole-6, the second reader five) reads both; the
# second reader of stage 160 that was taught on holes too reads them as well, when it is there.  Nothing is taught.
# The steps can be repeated: what is done is not done again.
#
#   MX_ENWIK8   the path of enwik8
#   MX_ENWIK9   the path of enwik9
#   MX_SQUAD    the folder with train-v1.1.json and dev-v1.1.json
#   MX_MEMORY   the memory of the 90 MB of enwik8 (cache-standard of stage 114)
E8=${MX_ENWIK8:?the path of enwik8}
E9=${MX_ENWIK9:?the path of enwik9}
SQUAD=${MX_SQUAD:?the folder with train-v1.1.json and dev-v1.1.json}
MEM=${MX_MEMORY:?the memory of enwik8}
cd "$(dirname "$0")" || exit 1
R=..
M5=../..
KEEP=$M5/colab/cells/enwik8__rotate124-foreign-s256-depth2-dm-256-e33.keep
FIRST=$M5/colab/pointers/whole-6.pt
AGAIN=$M5/colab/pointers/five.pt
TAUGHT=$R/stage160/data/heads/holes.pt
TAKEN=$M5/colab/pointers/taken.jsonl
PROBES=$R/stage145/data/school-probes.jsonl
COUNTS=$R/stage146/data/word-counts.npz
FIND=$R/stage156/data
DATA=data
LOGS=logs
FOREIGN=$DATA/tables/size-00900
for f in "$E8" "$E9" "$SQUAD/train-v1.1.json" "$SQUAD/dev-v1.1.json" "$MEM/meta.json" "$KEEP" "$FIRST" "$AGAIN" \
         "$TAKEN" "$PROBES" "$COUNTS" "$FIND/find-probes.jsonl" "$FIND/ll/five.find.npy"; do
  [ -s "$f" ] || { echo "$f is not there"; exit 1; }
done
mkdir -p $DATA/ll $DATA/states $LOGS || exit 1
say() { echo "$(date -u +%H:%M:%S) $*"; }
free_gb() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }

grep -q "^study8: " $LOGS/text161.log 2>/dev/null && [ -s $DATA/study8 ] || python3 -I text161.py \
  --train "$SQUAD/train-v1.1.json" --dev "$SQUAD/dev-v1.1.json" --enwik8 "$E8" --taken "$TAKEN" --probes "$PROBES" \
  --out $DATA > $LOGS/text161.log 2>&1 \
  || { echo "text161.py failed: $LOGS/text161.log"; exit 1; }
say "the text is made"

build() {  # build ORDER...
  grep -q "library133 done\|library133 stopped" $LOGS/tables-$1.log 2>/dev/null && return 0
  OMP_NUM_THREADS=1 python3 $R/stage153/tables153.py --also $DATA/study8 -- --enwik8 "$E8" --enwik9 "$E9" \
    --out $DATA/tables --orders "$@" > $LOGS/tables-$1.log 2>&1
}
if ! [ -e $DATA/states/study/done ]; then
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
  OMP_NUM_THREADS=4 python3 $R/stage139/prepare139.py --text $DATA/study8 --enwik8 "$E8" --source "$MEM" \
    --pairs-from "$KEEP" --cache $DATA/cache-study > $LOGS/prepare-study.log 2>&1 \
    || { echo "prepare139.py failed: $LOGS/prepare-study.log"; exit 1; }
  OMP_NUM_THREADS=4 python3 $R/stage144/states144.py --keep "$KEEP" --out $DATA/states/study --text $DATA/study8 \
    --cache $DATA/cache-study --foreign $FOREIGN --split test > $LOGS/states-study.log 2>&1
  [ -e $DATA/states/study/done ] || { echo "states144.py failed: $LOGS/states-study.log"; exit 1; }
  python3 -c 'import os, shutil, sys
path = os.path.abspath(sys.argv[1])
assert os.path.basename(path) == "cache-study" and os.path.isdir(path)
shutil.rmtree(path)' $DATA/cache-study
  say "the states of the cell are kept: $(grep STATES144 $LOGS/states-study.log | cut -c1-120)"
  # the tables are not needed any more: the disk is short
  python3 -c 'import os, shutil, sys
path = os.path.abspath(sys.argv[1])
assert path.endswith("/stage161/data/tables") and os.path.isdir(path)
shutil.rmtree(path)' $DATA/tables
fi

read2() {  # read2 NAME HEAD
  grep -q "POINT148 .* reads " $LOGS/read-$1-study.log 2>/dev/null && [ -s $DATA/ll/$1.study.npy ] && return 0
  OMP_NUM_THREADS=2 python3 $R/stage148/point148.py read --first $FIRST --again $2 --counts $COUNTS \
    --states $DATA/states/study --out $DATA/ll/$1.study.npy > $LOGS/read-$1-study.log 2>&1
  grep -q "POINT148 .* reads " $LOGS/read-$1-study.log
}
read2 five $AGAIN &
r1=$!
if [ -s $TAUGHT ]; then
  read2 holes $TAUGHT &
  r2=$!
  wait $r1 $r2 || true
  [ -s $DATA/ll/holes.study.npy ] || { echo "the reading by holes failed: $LOGS/read-holes-study.log"; exit 1; }
else
  wait $r1 || true
  say "the reader of stage 160 is not there: the ready device reads alone"
fi
[ -s $DATA/ll/five.study.npy ] || { echo "the reading failed: $LOGS/read-five-study.log"; exit 1; }
say "the text is read: $(grep "POINT148 .* reads " $LOGS/read-five-study.log | cut -c1-150)"

OMP_NUM_THREADS=4 python3 decide161.py > $LOGS/decision.txt 2> $LOGS/decision.err \
  || { echo "decide161.py failed: $LOGS/decision.err"; exit 1; }
cat $LOGS/decision.txt
say "run161 done"
