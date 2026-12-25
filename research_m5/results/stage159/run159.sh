#!/bin/bash
# Stage 159: the page is edited.  The ready device (the cell with the library of 900 MB, the first reading whole-6,
# the second reader five) reads the questions on pages where the answer is replaced by the answer of another question
# or by a made string (text159.py).  Nothing is taught.  The steps can be repeated: what is done is not done again.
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
TAKEN=$M5/colab/pointers/taken.jsonl
PROBES=$R/stage145/data/school-probes.jsonl
TAUGHT=$R/stage151/data/school-probes-3.jsonl
COUNTS=$R/stage146/data/word-counts.npz
DATA=data
LOGS=logs
FOREIGN=$DATA/tables/size-00900
for f in "$E8" "$E9" "$SQUAD/train-v1.1.json" "$SQUAD/dev-v1.1.json" "$MEM/meta.json" "$KEEP" "$FIRST" "$AGAIN" \
         "$TAKEN" "$PROBES" "$TAUGHT" "$COUNTS"; do
  [ -s "$f" ] || { echo "$f is not there"; exit 1; }
done
mkdir -p $DATA/ll $DATA/states $LOGS || exit 1
say() { echo "$(date -u +%H:%M:%S) $*"; }
free_gb() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }

grep -q "^known8: " $LOGS/text159.log 2>/dev/null && [ -s $DATA/edit8 ] && [ -s $DATA/known8 ] || python3 -I text159.py \
  --train "$SQUAD/train-v1.1.json" --dev "$SQUAD/dev-v1.1.json" --enwik8 "$E8" --taken "$TAKEN" --probes "$PROBES" \
  --school-probes "$TAUGHT" --out $DATA > $LOGS/text159.log 2>&1 \
  || { echo "text159.py failed: $LOGS/text159.log"; exit 1; }
say "the texts are made"

build() {  # build ORDER...
  grep -q "library133 done\|library133 stopped" $LOGS/tables-$1.log 2>/dev/null && return 0
  OMP_NUM_THREADS=1 python3 $R/stage153/tables153.py --also $DATA/edit8 $DATA/known8 -- --enwik8 "$E8" --enwik9 "$E9" \
    --out $DATA/tables --orders "$@" > $LOGS/tables-$1.log 2>&1
}
if ! [ -e $DATA/states/edit/done ] || ! [ -e $DATA/states/known/done ]; then
  if ! [ -e $DATA/tables/done ]; then
    if [ "$(free_gb)" -ge 13 ]; then  # three processes: a process takes more than 4 GB of memory with two texts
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
  for text in edit known; do
    [ -e $DATA/states/$text/done ] && continue
    OMP_NUM_THREADS=4 python3 $R/stage139/prepare139.py --text $DATA/${text}8 --enwik8 "$E8" --source "$MEM" \
      --pairs-from "$KEEP" --cache $DATA/cache-$text > $LOGS/prepare-$text.log 2>&1 \
      || { echo "prepare139.py failed: $LOGS/prepare-$text.log"; exit 1; }
    OMP_NUM_THREADS=4 python3 $R/stage144/states144.py --keep "$KEEP" --out $DATA/states/$text --text $DATA/${text}8 \
      --cache $DATA/cache-$text --foreign $FOREIGN --split test > $LOGS/states-$text.log 2>&1
    [ -e $DATA/states/$text/done ] || { echo "states144.py failed: $LOGS/states-$text.log"; exit 1; }
    python3 -c 'import os, shutil, sys
path = os.path.abspath(sys.argv[1])
assert os.path.basename(path) in ("cache-edit", "cache-known") and os.path.isdir(path)
shutil.rmtree(path)' $DATA/cache-$text
    say "the states of the cell are kept: $(grep STATES144 $LOGS/states-$text.log | cut -c1-120)"
  done
  # the tables are not needed any more: the disk is short
  python3 -c 'import os, shutil, sys
path = os.path.abspath(sys.argv[1])
assert path.endswith("/stage159/data/tables") and os.path.isdir(path)
shutil.rmtree(path)' $DATA/tables
fi

read2() {  # read2 TEXT
  grep -q "POINT148 .* reads " $LOGS/read-five-$1.log 2>/dev/null && [ -s $DATA/ll/five.$1.npy ] && return 0
  OMP_NUM_THREADS=2 python3 $R/stage148/point148.py read --first $FIRST --again $AGAIN --counts $COUNTS \
    --states $DATA/states/$1 --out $DATA/ll/five.$1.npy > $LOGS/read-five-$1.log 2>&1
  grep -q "POINT148 .* reads " $LOGS/read-five-$1.log
}
if [ "$(free_gb)" -ge 8 ]; then
  read2 edit &
  r1=$!
  read2 known &
  r2=$!
  wait $r1 $r2 || true
else
  read2 edit
  read2 known
fi
for text in edit known; do
  [ -s $DATA/ll/five.$text.npy ] || { echo "the reading of $text failed: $LOGS/read-five-$text.log"; exit 1; }
done
say "both texts are read: $(grep "POINT148 .* reads " $LOGS/read-five-edit.log | cut -c1-150)"

OMP_NUM_THREADS=4 python3 decide159.py > $LOGS/decision.txt 2> $LOGS/decision.err \
  || { echo "decide159.py failed: $LOGS/decision.err"; exit 1; }
cat $LOGS/decision.txt
say "run159 done"
