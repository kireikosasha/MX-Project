#!/bin/bash
# Stage 163: a school of sentences from elsewhere.  A text of questions nobody wrote (text163.py): a question is made
# of a sentence of another paragraph that says what the page says.  Three second readers of the form of stage 155 on
# the first reading whole-6: cross (this text only, no question of a person), few (a sixteenth of the first school
# text of real questions) and then (begins from cross, then is taught as few).  All read the real questions with the
# page given.  The steps can be repeated: what is done is not done again.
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
COUNTS=$R/stage146/data/word-counts.npz
FIND=$R/stage156/data
SCHOOL1=$R/stage145/data/states/squad-school
VALID=$R/stage145/data/states/squad-valid
PLAIN=$R/stage144/data/states/plain
SHARE=0.0625
DATA=data
LOGS=logs
FOREIGN=$DATA/tables/size-00900
for f in "$E8" "$E9" "$SQUAD/train-v1.1.json" "$SQUAD/dev-v1.1.json" "$MEM/meta.json" "$KEEP" "$FIRST" "$TAKEN" \
         "$PROBES" "$COUNTS" "$FIND/find-probes.jsonl" "$R/stage155/data/heads/three.pt" \
         "$R/stage155/data/ll/three.squad-valid.npy" "$R/stage155/data/ll/five.squad-valid.npy" \
         "$R/stage155/data/ll/whole-6.squad-valid.npy" "$R/stage156/data/ll/whole-6.find.npy" \
         "$R/stage158/data/ll/three.find.npy" "$FIND/ll/five.find.npy" "$R/stage160/data/heads/alone.pt" \
         "$R/stage160/data/ll/alone.find.npy" "$R/stage160/data/ll/alone.squad-valid.npy"; do
  [ -s "$f" ] || { echo "$f is not there"; exit 1; }
done
for s in $SCHOOL1 $VALID $PLAIN $FIND/states/find; do
  [ -e $s/done ] || { echo "the kept states $s are not there"; exit 1; }
done
mkdir -p $DATA/ll $DATA/states $DATA/cache $DATA/heads $LOGS || exit 1
say() { echo "$(date -u +%H:%M:%S) $*"; }
free_gb() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }

grep -q "^cross8: " $LOGS/text163.log 2>/dev/null && [ -s $DATA/cross8 ] || python3 -I text163.py \
  --train "$SQUAD/train-v1.1.json" --dev "$SQUAD/dev-v1.1.json" --enwik8 "$E8" --taken "$TAKEN" --probes "$PROBES" \
  --out $DATA > $LOGS/text163.log 2>&1 \
  || { echo "text163.py failed: $LOGS/text163.log"; exit 1; }
say "the text is made"

build() {  # build ORDER...
  grep -q "library133 done\|library133 stopped" $LOGS/tables-$1.log 2>/dev/null && return 0
  OMP_NUM_THREADS=1 python3 $R/stage153/tables153.py --also $DATA/cross8 -- --enwik8 "$E8" --enwik9 "$E9" \
    --out $DATA/tables --orders "$@" > $LOGS/tables-$1.log 2>&1
}
if ! [ -e $DATA/states/cross/done ]; then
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
  OMP_NUM_THREADS=4 python3 $R/stage139/prepare139.py --text $DATA/cross8 --enwik8 "$E8" --source "$MEM" \
    --pairs-from "$KEEP" --cache $DATA/cache-cross > $LOGS/prepare-cross.log 2>&1 \
    || { echo "prepare139.py failed: $LOGS/prepare-cross.log"; exit 1; }
  OMP_NUM_THREADS=4 python3 $R/stage144/states144.py --keep "$KEEP" --out $DATA/states/cross --text $DATA/cross8 \
    --cache $DATA/cache-cross --foreign $FOREIGN --split test > $LOGS/states-cross.log 2>&1
  [ -e $DATA/states/cross/done ] || { echo "states144.py failed: $LOGS/states-cross.log"; exit 1; }
  python3 -c 'import os, shutil, sys
path = os.path.abspath(sys.argv[1])
assert os.path.basename(path) == "cache-cross" and os.path.isdir(path)
shutil.rmtree(path)' $DATA/cache-cross
  say "the states of the cell are kept: $(grep STATES144 $LOGS/states-cross.log | cut -c1-120)"
  # the tables are not needed any more: the disk is short
  python3 -c 'import os, shutil, sys
path = os.path.abspath(sys.argv[1])
assert path.endswith("/stage163/data/tables") and os.path.isdir(path)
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
collect cross $DATA/states/cross &
c1=$!
collect plain $PLAIN --share 0.3 &
c2=$!
collect squad-valid $VALID &
c3=$!
wait $c1 $c2 $c3 || true
collect few $SCHOOL1 --share $SHARE || true
for text in cross plain squad-valid few; do
  [ -s $DATA/cache/$text.npz ] || { echo "the first reading of $text is not kept: $LOGS/collect-$text.log"; exit 1; }
done
say "the first readings are kept"

teach() {  # teach NAME [--start HEAD]: the school of the reader is in SCHOOLS and CACHES
  local name=$1
  shift
  grep -q "READER153 teach done" $LOGS/teach-$name.log 2>/dev/null && [ -s $DATA/heads/$name.pt ] && return 0
  OMP_NUM_THREADS=4 python3 reader163.py "$@" --first $FIRST --counts $COUNTS \
    --school $SCHOOLS --school-cache $CACHES \
    --plain $PLAIN --plain-cache $DATA/cache/plain.npz --dev $VALID --dev-cache $DATA/cache/squad-valid.npz \
    --probes $PROBES --out $DATA/heads/$name.pt --hidden 128 --attend 0 --epochs 6 --device cpu \
    > $LOGS/teach-$name.log 2>&1
  grep -q "READER153 teach done" $LOGS/teach-$name.log
}
SCHOOLS="$DATA/states/cross"
CACHES="$DATA/cache/cross.npz"
teach cross || { echo "the teaching failed: $LOGS/teach-cross.log"; exit 1; }
say "cross is taught: $(grep "teach done" $LOGS/teach-cross.log | cut -c1-160)"
SCHOOLS="$SCHOOL1"
CACHES="$DATA/cache/few.npz"
teach few || { echo "the teaching failed: $LOGS/teach-few.log"; exit 1; }
say "few is taught: $(grep "teach done" $LOGS/teach-few.log | cut -c1-160)"
teach then --start $DATA/heads/cross.pt || { echo "the teaching failed: $LOGS/teach-then.log"; exit 1; }
grep -q "READER163: the reader begins from cross.pt" $LOGS/teach-then.log || { echo "then did not begin from cross"; exit 1; }
say "then is taught: $(grep "teach done" $LOGS/teach-then.log | cut -c1-160)"

read2() {  # read2 NAME TEXT STATES
  grep -q "POINT148 .* reads " $LOGS/read-$1-$2.log 2>/dev/null && [ -s $DATA/ll/$1.$2.npy ] && return 0
  OMP_NUM_THREADS=1 python3 $R/stage148/point148.py read --first $FIRST --again $DATA/heads/$1.pt \
    --counts $COUNTS --states $3 --out $DATA/ll/$1.$2.npy > $LOGS/read-$1-$2.log 2>&1
  grep -q "POINT148 .* reads " $LOGS/read-$1-$2.log
}
read2 cross find $FIND/states/find &
r1=$!
read2 few find $FIND/states/find &
r2=$!
read2 then find $FIND/states/find &
r3=$!
read2 cross squad-valid $VALID &
r4=$!
wait $r1 $r2 $r3 $r4 || true
for pair in cross.find few.find then.find cross.squad-valid; do
  [ -s $DATA/ll/$pair.npy ] || { echo "the reading failed: $pair"; exit 1; }
done
say "the real questions are read"

# Added after the naming, before the run, with no rule: the same readers read every question alone on its page
# (alone8 of stage 162).  The look after stage 161: on a page of the school the place of a question says where its
# answer stands; alone it says nothing.
ALONE=$R/stage162/data
if [ -e $ALONE/states/alone/done ] && [ -s $ALONE/alone-probes.jsonl ] && [ -s $ALONE/ll/five.alone.npy ]; then
  r0=""
  if ! grep -q "POINT146 .* reads " $LOGS/read-whole-6-alone.log 2>/dev/null || ! [ -s $DATA/ll/whole-6.alone.npy ]; then
    OMP_NUM_THREADS=1 python3 $R/stage146/point146.py read --counts $COUNTS --states $ALONE/states/alone \
      --head $FIRST --out $DATA/ll/whole-6.alone.npy > $LOGS/read-whole-6-alone.log 2>&1 &
    r0=$!
  fi
  read2 cross alone $ALONE/states/alone &
  r1=$!
  read2 few alone $ALONE/states/alone &
  r2=$!
  read2 then alone $ALONE/states/alone &
  r3=$!
  wait $r0 $r1 $r2 $r3 || true
  for pair in whole-6.alone cross.alone few.alone then.alone; do
    [ -s $DATA/ll/$pair.npy ] || { echo "the reading failed: $pair"; exit 1; }
  done
  say "the questions alone are read"
else
  say "alone8 of stage 162 is not there: the questions alone are not read"
fi

OMP_NUM_THREADS=4 python3 decide163.py --part dev > $LOGS/decision-dev.txt 2> $LOGS/decision-dev.err \
  || { echo "decide163.py failed: $LOGS/decision-dev.err"; exit 1; }
OMP_NUM_THREADS=4 python3 decide163.py > $LOGS/decision.txt 2> $LOGS/decision.err \
  || { echo "decide163.py failed: $LOGS/decision.err"; exit 1; }
cat $LOGS/decision.txt
say "run163 done"
