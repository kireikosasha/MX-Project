#!/bin/bash
# Stage 160: a school of holes.  A text of questions made of the sentences themselves (text160.py) is added to the
# three school texts of real questions; a second reader of the form of stage 155 is taught on the four (holes),
# another one on the text of holes only (alone); both read the real questions with the page given.  The steps can
# be repeated: what is done is not done again.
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
TAKEN=$M5/colab/pointers/taken.jsonl
PROBES=$R/stage145/data/school-probes.jsonl
PAGES=$R/stage151/data/school-probes-4.jsonl
COUNTS=$R/stage146/data/word-counts.npz
FIND=$R/stage156/data
SCHOOL1=$R/stage145/data/states/squad-school
SCHOOL2=$R/stage151/data/states/school-2
SCHOOL3=$R/stage151/data/states/school-3
VALID=$R/stage145/data/states/squad-valid
PLAIN=$R/stage144/data/states/plain
DATA=data
LOGS=logs
FOREIGN=$DATA/tables/size-00900
for f in "$E8" "$E9" "$SQUAD/train-v1.1.json" "$SQUAD/dev-v1.1.json" "$MEM/meta.json" "$KEEP" "$FIRST" "$TAKEN" \
         "$PROBES" "$PAGES" "$COUNTS" "$FIND/find-probes.jsonl" "$R/stage155/data/heads/three.pt" \
         "$R/stage155/data/ll/three.squad-valid.npy" "$R/stage155/data/ll/five.squad-valid.npy" \
         "$R/stage158/data/ll/three.find.npy" "$FIND/ll/five.find.npy"; do
  [ -s "$f" ] || { echo "$f is not there"; exit 1; }
done
for s in $SCHOOL1 $SCHOOL2 $SCHOOL3 $VALID $PLAIN $FIND/states/find; do
  [ -e $s/done ] || { echo "the kept states $s are not there"; exit 1; }
done
mkdir -p $DATA/ll $DATA/states $DATA/cache $DATA/heads $LOGS || exit 1
say() { echo "$(date -u +%H:%M:%S) $*"; }
free_gb() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }

grep -q "^holes8: " $LOGS/text160.log 2>/dev/null && [ -s $DATA/holes8 ] || python3 -I text160.py \
  --train "$SQUAD/train-v1.1.json" --dev "$SQUAD/dev-v1.1.json" --enwik8 "$E8" --taken "$TAKEN" --probes "$PROBES" \
  --school-probes "$PAGES" --out $DATA > $LOGS/text160.log 2>&1 \
  || { echo "text160.py failed: $LOGS/text160.log"; exit 1; }
say "the text is made"

build() {  # build ORDER...
  grep -q "library133 done\|library133 stopped" $LOGS/tables-$1.log 2>/dev/null && return 0
  OMP_NUM_THREADS=1 python3 $R/stage153/tables153.py --also $DATA/holes8 -- --enwik8 "$E8" --enwik9 "$E9" \
    --out $DATA/tables --orders "$@" > $LOGS/tables-$1.log 2>&1
}
if ! [ -e $DATA/states/holes/done ]; then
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
  OMP_NUM_THREADS=4 python3 $R/stage139/prepare139.py --text $DATA/holes8 --enwik8 "$E8" --source "$MEM" \
    --pairs-from "$KEEP" --cache $DATA/cache-holes > $LOGS/prepare-holes.log 2>&1 \
    || { echo "prepare139.py failed: $LOGS/prepare-holes.log"; exit 1; }
  OMP_NUM_THREADS=4 python3 $R/stage144/states144.py --keep "$KEEP" --out $DATA/states/holes --text $DATA/holes8 \
    --cache $DATA/cache-holes --foreign $FOREIGN --split test > $LOGS/states-holes.log 2>&1
  [ -e $DATA/states/holes/done ] || { echo "states144.py failed: $LOGS/states-holes.log"; exit 1; }
  python3 -c 'import os, shutil, sys
path = os.path.abspath(sys.argv[1])
assert os.path.basename(path) == "cache-holes" and os.path.isdir(path)
shutil.rmtree(path)' $DATA/cache-holes
  say "the states of the cell are kept: $(grep STATES144 $LOGS/states-holes.log | cut -c1-120)"
  # the tables are not needed any more: the disk is short
  python3 -c 'import os, shutil, sys
path = os.path.abspath(sys.argv[1])
assert path.endswith("/stage160/data/tables") and os.path.isdir(path)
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
collect squad-school $SCHOOL1 &
c1=$!
collect school-2 $SCHOOL2 &
c2=$!
collect school-3 $SCHOOL3 &
c3=$!
wait $c1 $c2 $c3 || true
collect holes $DATA/states/holes &
c1=$!
collect plain $PLAIN --share 0.3 &
c2=$!
collect squad-valid $VALID &
c3=$!
wait $c1 $c2 $c3 || true
for text in squad-school school-2 school-3 holes plain squad-valid; do
  [ -s $DATA/cache/$text.npz ] || { echo "the first reading of $text is not kept: $LOGS/collect-$text.log"; exit 1; }
done
say "the first readings are kept"

teach() {  # teach NAME: the school of the reader is in SCHOOLS and CACHES
  grep -q "READER153 teach done" $LOGS/teach-$1.log 2>/dev/null && [ -s $DATA/heads/$1.pt ] && return 0
  OMP_NUM_THREADS=4 python3 $R/stage155/reader155.py --first $FIRST --counts $COUNTS \
    --school $SCHOOLS --school-cache $CACHES \
    --plain $PLAIN --plain-cache $DATA/cache/plain.npz --dev $VALID --dev-cache $DATA/cache/squad-valid.npz \
    --probes $PROBES --out $DATA/heads/$1.pt --hidden 128 --attend 0 --epochs 6 --device cpu \
    > $LOGS/teach-$1.log 2>&1
  grep -q "READER153 teach done" $LOGS/teach-$1.log
}
SCHOOLS="$SCHOOL1 $SCHOOL2 $SCHOOL3 $DATA/states/holes"
CACHES="$DATA/cache/squad-school.npz $DATA/cache/school-2.npz $DATA/cache/school-3.npz $DATA/cache/holes.npz"
teach holes || { echo "the teaching failed: $LOGS/teach-holes.log"; exit 1; }
say "holes is taught: $(grep "teach done" $LOGS/teach-holes.log | cut -c1-160)"
SCHOOLS="$DATA/states/holes"
CACHES="$DATA/cache/holes.npz"
teach alone || { echo "the teaching failed: $LOGS/teach-alone.log"; exit 1; }
say "alone is taught: $(grep "teach done" $LOGS/teach-alone.log | cut -c1-160)"

read2() {  # read2 NAME TEXT STATES
  grep -q "POINT148 .* reads " $LOGS/read-$1-$2.log 2>/dev/null && [ -s $DATA/ll/$1.$2.npy ] && return 0
  OMP_NUM_THREADS=1 python3 $R/stage148/point148.py read --first $FIRST --again $DATA/heads/$1.pt \
    --counts $COUNTS --states $3 --out $DATA/ll/$1.$2.npy > $LOGS/read-$1-$2.log 2>&1
  grep -q "POINT148 .* reads " $LOGS/read-$1-$2.log
}
read2 holes find $FIND/states/find &
r1=$!
read2 holes squad-valid $VALID &
r2=$!
read2 alone find $FIND/states/find &
r3=$!
read2 alone squad-valid $VALID &
r4=$!
wait $r1 $r2 $r3 $r4 || true
for name in holes alone; do
  for text in find squad-valid; do
    [ -s $DATA/ll/$name.$text.npy ] || { echo "the reading of $text failed: $LOGS/read-$name-$text.log"; exit 1; }
  done
done
say "the real questions are read"

OMP_NUM_THREADS=4 python3 decide160.py --part dev > $LOGS/decision-dev.txt 2> $LOGS/decision-dev.err \
  || { echo "decide160.py failed: $LOGS/decision-dev.err"; exit 1; }
OMP_NUM_THREADS=4 python3 decide160.py > $LOGS/decision.txt 2> $LOGS/decision.err \
  || { echo "decide160.py failed: $LOGS/decision.err"; exit 1; }
cat $LOGS/decision.txt
say "run160 done"
