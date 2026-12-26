#!/bin/bash
# Stage 168: the whole device taught on five school texts where the place of a question says nothing.  Stage 166
# taught both readings on one such text, and the device read a question that stands alone better (+2.6 points);
# README had decided before that run that the device is then taught again on five.  The five texts: shuf8 of stage
# 164 (the school text 1) and the school texts 2..5 of stage 151 with the questions of every page in a random order
# (stage164/text164.py, unchanged).  The library is 900 MB, as in the texts the device is read on.  The first
# reading first5 has the form of whole-6 and its six rounds (stage150/teach150.py, unchanged), the second reader
# shuf5 the form of five and its six epochs (stage155/reader155.py, unchanged); every round and every epoch is
# chosen by the dev half of the questions that stand alone on their pages (alone8 of stage 162).  The device reads
# the questions alone, the pages of find8 of stage 156 (the page given, the page a search found) and sole8
# (text168.py): the page a search found with the question alone on it; the ready device (whole-6, five) and, when
# MX_GPTPY is given, the reference of stage 165 read sole8 too.  The steps can be repeated: what is done is not
# done again.
#
#   MX_ENWIK8, MX_ENWIK9   the paths of enwik8 and enwik9
#   MX_MEMORY              the memory of the 90 MB of enwik8 (cache-standard of stage 114)
#   MX_GPTPY, MX_GPT       a python with transformers and the folder that holds gpt2 (the reference reads sole8)
#   MX_ONLY=states         stop when the states of the cell on the four new texts are kept
#   MX_SMALL=1             a trial: the texts, the tables and the states are made as in the run and stay for it;
#                          then 60 blocks and one round for the first reading, small shares and one epoch for the
#                          second, in data-small and logs-small; nothing reads the questions of the test half
E8=${MX_ENWIK8:?the path of enwik8}
E9=${MX_ENWIK9:?the path of enwik9}
MEM=${MX_MEMORY:?the memory of enwik8}
cd "$(dirname "$0")" || exit 1
R=..
M5=../..
KEEP=$M5/colab/cells/enwik8__rotate124-foreign-s256-depth2-dm-256-e33.keep
READY1=$M5/colab/pointers/whole-6.pt
READY2=$M5/colab/pointers/five.pt
FORM="--search --start 3 --prefix --relative"
COUNTS=$R/stage146/data/word-counts.npz
FIND=$R/stage156/data
ALONE=$R/stage162/data
PLAIN=$R/stage144/data/states/plain
ONE=$R/stage164/data
GPT165=$R/stage165/data/gpt165.pt
DEVPROBES=$ONE/alone-dev-probes.jsonl
BASE=data
BLOGS=logs
if [ "${MX_SMALL:-0}" = 1 ]; then
  DATA=data-small; LOGS=logs-small; ROUNDS=1; EPOCHS=1; TRIAL="--blocks 60"; PART="--share 0.03"; PLAINSHARE=0.03
else
  DATA=data; LOGS=logs; ROUNDS=6; EPOCHS=6; TRIAL=""; PART=""; PLAINSHARE=0.3
fi
for f in "$E8" "$E9" "$MEM/meta.json" "$KEEP" "$READY1" "$READY2" "$COUNTS" "$DEVPROBES" "$FIND/find8" \
         "$FIND/find-probes.jsonl" "$ALONE/alone-probes.jsonl" "$ALONE/ll/five.alone.npy" "$FIND/ll/five.find.npy" \
         "$FIND/ll/whole-6.find.npy" "$ONE/ll/whole-6.alone.npy" "$R/stage166/data/ll/shuf2.alone.npy" \
         "$R/stage166/data/ll/shuf2.find.npy" "$R/stage166/data/ll/first-shuf.alone.npy" \
         "$R/stage165/data/gpt165.alone.jsonl" "$R/stage165/data/gpt165.find.jsonl" \
         "$R/stage165/data/gpt165.school.jsonl" "$R/stage162/data/gpt162.alone.jsonl" \
         "$R/stage162/data/gpt162.find.jsonl" "$R/stage162/data/gpt162.school.jsonl"; do
  [ -s "$f" ] || { echo "$f is not there"; exit 1; }
done
for s in $PLAIN $FIND/states/find $ALONE/states/alone $ONE/states/shuf; do
  [ -e $s/done ] || { echo "the kept states $s are not there"; exit 1; }
done
mkdir -p $BASE/states $BLOGS $DATA/ll $DATA/cache $DATA/heads $LOGS || exit 1
say() { echo "$(date -u +%H:%M:%S) $*"; }
free_gb() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }
disk_mb() { df --output=avail -BM . | tail -1 | tr -dc 0-9; }
gone() {  # gone PATH TAIL...: a folder or a file of this stage is removed, when its path ends as one of the tails
  python3 -c 'import os, shutil, sys
path = os.path.abspath(sys.argv[1])
assert "/stage168/" in path and any(path.endswith(tail) for tail in sys.argv[2:]), path
if os.path.isdir(path):
    shutil.rmtree(path)
elif os.path.exists(path):
    os.remove(path)' "$@"
}
build() {  # build TAG ORDER...: the tables of the library for the texts of $ALSO
  local tag=$1
  shift
  grep -q "library133 done\|library133 stopped" $BLOGS/tables-$tag-$1.log 2>/dev/null && return 0
  OMP_NUM_THREADS=1 python3 $R/stage153/tables153.py --also $ALSO -- --enwik8 "$E8" --enwik9 "$E9" \
    --out $BASE/tables-$tag --orders "$@" > $BLOGS/tables-$tag-$1.log 2>&1
}
tables() {  # tables TAG: all the orders, in data/tables-TAG; three builders side by side when the memory lets
  local tag=$1 g k p1 p2 p3
  [ -e $BASE/tables-$tag/done ] && return 0
  if [ "$(free_gb)" -ge 12 ]; then
    build $tag 32 24 16 &
    p1=$!
    build $tag 12 &
    p2=$!
    build $tag 8 &
    p3=$!
    wait $p1 $p2 $p3
    set -- 32 12 8
  else
    build $tag 32 24 16
    build $tag 12 8
    set -- 32 12
  fi
  for g in "$@"; do
    grep -q "library133 done\|library133 stopped" $BLOGS/tables-$tag-$g.log || { echo "the tables failed: $BLOGS/tables-$tag-$g.log"; return 1; }
  done
  for k in 8 12 16 24 32; do
    [ -s $BASE/tables-$tag/size-00900/order-$k.pair.npy ] || { echo "no table of order $k in $BASE/tables-$tag"; return 1; }
  done
  touch $BASE/tables-$tag/done
  say "the tables of the library ($tag): $(cat $BASE/tables-$tag/size-00900/bytes.txt) bytes of enwik9 counted, $(du -sm $BASE/tables-$tag | cut -f1) MB"
}
states() {  # states NAME TEXT TAG: the states of the cell on the pages of TEXT, with the tables of TAG
  local name=$1 text=$2 tag=$3
  [ -e $BASE/states/$name/done ] && return 0
  OMP_NUM_THREADS=4 python3 $R/stage139/prepare139.py --text $text --enwik8 "$E8" --source "$MEM" \
    --pairs-from "$KEEP" --cache $BASE/cache-$name > $BLOGS/prepare-$name.log 2>&1 \
    || { echo "prepare139.py failed: $BLOGS/prepare-$name.log"; return 1; }
  OMP_NUM_THREADS=4 python3 $R/stage144/states144.py --keep "$KEEP" --out $BASE/states/$name --text $text \
    --cache $BASE/cache-$name --foreign $BASE/tables-$tag/size-00900 --split test > $BLOGS/states-$name.log 2>&1
  [ -e $BASE/states/$name/done ] || { echo "states144.py failed: $BLOGS/states-$name.log"; return 1; }
  gone $BASE/cache-$name /data/cache-t2 /data/cache-t3 /data/cache-t4 /data/cache-t5 /data/cache-sole || return 1
  say "$name: the states of the cell are kept: $(grep STATES144 $BLOGS/states-$name.log | cut -c1-120)"
}

# the four new texts, the tables of the library for them, the states of the cell on their pages
all_states() { for n in 2 3 4 5; do [ -e $BASE/states/t$n/done ] || return 1; done; }
if ! all_states; then
  # the states take 4.3 GB and stay; what the first reading gives takes 6.3 GB more, later
  [ "$(disk_mb)" -ge "${MX_DISK_STATES:-11000}" ] || { echo "only $(disk_mb) MB of disk for the states and what follows"; exit 1; }
  for n in 2 3 4 5; do
    grep -q "^shuf8: " $BLOGS/text-$n.log 2>/dev/null && [ -s $BASE/t$n/shuf8 ] || python3 -I $R/stage164/text164.py \
      --school $R/stage151/data/school8-$n --probes $R/stage151/data/school-probes-$n.jsonl --out $BASE/t$n \
      > $BLOGS/text-$n.log 2>&1 || { echo "text164.py failed: $BLOGS/text-$n.log"; exit 1; }
  done
  say "the texts are made"
  ALSO="$BASE/t2/shuf8 $BASE/t3/shuf8 $BASE/t4/shuf8 $BASE/t5/shuf8"
  tables school || exit 1
  for n in 2 3 4 5; do
    states t$n $BASE/t$n/shuf8 school || exit 1
  done
  # the tables and the texts are not needed any more (the texts are made again in two seconds): the disk is short
  gone $BASE/tables-school /stage168/data/tables-school || exit 1
  for n in 2 3 4 5; do
    gone $BASE/t$n/shuf8 /data/t2/shuf8 /data/t3/shuf8 /data/t4/shuf8 /data/t5/shuf8 || exit 1
  done
fi
say "the states of the cell on the four new texts are kept: $(du -sm $BASE/states | cut -f1) MB"
[ "${MX_ONLY:-}" = states ] && exit 0
SCHOOLS="$ONE/states/shuf $BASE/states/t2 $BASE/states/t3 $BASE/states/t4 $BASE/states/t5"

# the first reading: from scratch, in the five texts
grep -q "TEACH150 teach done" $LOGS/teach-first5.log 2>/dev/null && [ -s $DATA/heads/first5.pt ] || \
  OMP_NUM_THREADS=4 python3 $R/stage150/teach150.py --counts $COUNTS --like $READY1 $FORM --plain $PLAIN \
    --school $SCHOOLS --dev $ALONE/states/alone --probes $DEVPROBES --epochs $ROUNDS $TRIAL \
    --head $DATA/heads/first5.pt > $LOGS/teach-first5.log 2>&1
grep -q "TEACH150 teach done" $LOGS/teach-first5.log && [ -s $DATA/heads/first5.pt ] \
  || { echo "the first reading failed: $LOGS/teach-first5.log"; exit 1; }
say "first5 is taught: $(grep "teach done" $LOGS/teach-first5.log | cut -c1-170)"

# what the first reading gives is kept: the five texts, the questions alone, a piece of plain text
taught() { grep -q "READER153 teach done" $LOGS/teach-shuf5.log 2>/dev/null && [ -s $DATA/heads/shuf5.pt ]; }
collect() {  # collect NAME STATES [--share S]
  local name=$1 states=$2
  shift 2
  grep -q "POINT148 collect " $LOGS/collect-$name.log 2>/dev/null && [ -s $DATA/cache/$name.npz ] && return 0
  OMP_NUM_THREADS=1 python3 $R/stage148/point148.py collect --first $DATA/heads/first5.pt --counts $COUNTS \
    --states $states --out $DATA/cache/$name.npz "$@" > $LOGS/collect-$name.log 2>&1
  grep -q "POINT148 collect " $LOGS/collect-$name.log
}
if ! taught; then
  [ "$(disk_mb)" -ge "${MX_DISK_CACHE:-6700}" ] || [ -n "$PART" ] \
    || { echo "only $(disk_mb) MB of disk for what the first reading gives"; exit 1; }
  collect t1 $ONE/states/shuf $PART &
  c1=$!
  collect t2 $BASE/states/t2 $PART &
  c2=$!
  collect t3 $BASE/states/t3 $PART &
  c3=$!
  wait $c1 $c2 $c3 || true
  collect t4 $BASE/states/t4 $PART &
  c1=$!
  collect t5 $BASE/states/t5 $PART &
  c2=$!
  collect alone $ALONE/states/alone &
  c3=$!
  wait $c1 $c2 $c3 || true
  collect plain $PLAIN --share $PLAINSHARE || true
  for name in t1 t2 t3 t4 t5 alone plain; do
    [ -s $DATA/cache/$name.npz ] || { echo "the first reading of $name is not kept: $LOGS/collect-$name.log"; exit 1; }
  done
  say "what the first reading gives is kept: $(du -sm $DATA/cache | cut -f1) MB"

  # the second reader: in the five texts; the epoch is chosen by the questions alone
  CACHES=""
  for name in t1 t2 t3 t4 t5; do
    CACHES="$CACHES $DATA/cache/$name.npz"
  done
  OMP_NUM_THREADS=4 python3 $R/stage155/reader155.py --first $DATA/heads/first5.pt --counts $COUNTS \
    --school $SCHOOLS --school-cache $CACHES --plain $PLAIN --plain-cache $DATA/cache/plain.npz \
    --dev $ALONE/states/alone --dev-cache $DATA/cache/alone.npz --probes $DEVPROBES --out $DATA/heads/shuf5.pt \
    --hidden 128 --attend 0 --epochs $EPOCHS --device cpu > $LOGS/teach-shuf5.log 2>&1
  taught || { echo "the teaching failed: $LOGS/teach-shuf5.log"; exit 1; }
fi
say "shuf5 is taught: $(grep "teach done" $LOGS/teach-shuf5.log | cut -c1-160)"
# what was kept of the first reading is not needed any more: the disk is short
gone $DATA/cache /stage168/data/cache /stage168/data-small/cache || exit 1
if [ "${MX_SMALL:-0}" = 1 ]; then
  say "run168 small done: nothing has read the questions of the test half"
  exit 0
fi

# the readings
read2() {  # read2 NAME FIRST AGAIN TEXT STATES: a device
  grep -q "POINT148 .* reads " $LOGS/read-$1-$4.log 2>/dev/null && [ -s $DATA/ll/$1.$4.npy ] && return 0
  OMP_NUM_THREADS=1 python3 $R/stage148/point148.py read --first $2 --again $3 --counts $COUNTS --states $5 \
    --out $DATA/ll/$1.$4.npy > $LOGS/read-$1-$4.log 2>&1
  grep -q "POINT148 .* reads " $LOGS/read-$1-$4.log
}
read1() {  # read1 NAME HEAD TEXT STATES: a first reading alone
  grep -q "POINT146 .* reads " $LOGS/read-$1-$3.log 2>/dev/null && [ -s $DATA/ll/$1.$3.npy ] && return 0
  OMP_NUM_THREADS=1 python3 $R/stage146/point146.py read --counts $COUNTS --states $4 --head $2 \
    --out $DATA/ll/$1.$3.npy > $LOGS/read-$1-$3.log 2>&1
  grep -q "POINT146 .* reads " $LOGS/read-$1-$3.log
}
NEW1=$DATA/heads/first5.pt
NEW2=$DATA/heads/shuf5.pt
# the device and its first reading alone, on the questions alone and on the pages of find8
read2 shuf5 $NEW1 $NEW2 alone $ALONE/states/alone &
r1=$!
read2 shuf5 $NEW1 $NEW2 find $FIND/states/find &
r2=$!
read1 first5 $NEW1 alone $ALONE/states/alone &
r3=$!
read1 first5 $NEW1 find $FIND/states/find &
r4=$!
wait $r1 $r2 $r3 $r4 || true
for pair in shuf5.alone shuf5.find first5.alone first5.find; do
  [ -s $DATA/ll/$pair.npy ] || { echo "the reading failed: $pair"; exit 1; }
done
say "the questions alone and the pages of find8 are read"

# the page a search found, the question alone: the text, the tables for it, the states of the cell, the readings
if ! [ -e $BASE/states/sole/done ]; then
  grep -q "^sole8: " $BLOGS/text-sole.log 2>/dev/null && [ -s $BASE/sole/sole8 ] || python3 -I text168.py \
    --find $FIND/find8 --probes $FIND/find-probes.jsonl --out $BASE/sole > $BLOGS/text-sole.log 2>&1 \
    || { echo "text168.py failed: $BLOGS/text-sole.log"; exit 1; }
  ALSO="$BASE/sole/sole8"
  tables sole || exit 1
  states sole $BASE/sole/sole8 sole || exit 1
  gone $BASE/tables-sole /stage168/data/tables-sole || exit 1
fi
[ -s $BASE/sole/sole8 ] && [ -s $BASE/sole/sole-probes.jsonl ] || { echo "sole8 is not there"; exit 1; }
read2 shuf5 $NEW1 $NEW2 sole $BASE/states/sole &
r1=$!
read2 five $READY1 $READY2 sole $BASE/states/sole &
r2=$!
read1 first5 $NEW1 sole $BASE/states/sole &
r3=$!
read1 whole-6 $READY1 sole $BASE/states/sole &
r4=$!
wait $r1 $r2 $r3 $r4 || true
for pair in shuf5.sole five.sole first5.sole whole-6.sole; do
  [ -s $DATA/ll/$pair.npy ] || { echo "the reading failed: $pair"; exit 1; }
done
say "sole8 is read by the devices"
if [ -n "${MX_GPTPY:-}" ] && [ -s "$GPT165" ]; then
  grep -q "TUNE165 done" $LOGS/tune-sole.log 2>/dev/null && [ -s $DATA/gpt165.sole.jsonl ] || \
    OMP_NUM_THREADS=4 "$MX_GPTPY" -I $R/stage165/tune165.py --model "${MX_GPT:?the folder that holds gpt2}/gpt2" \
      --school $ONE/shuf8 --dev $ALONE/alone8 $ALONE/alone-probes.jsonl taught --save "$GPT165" --out $DATA \
      --read sole $BASE/sole/sole8 $BASE/sole/sole-probes.jsonl taught any > $LOGS/tune-sole.log 2>&1
  grep -q "TUNE165 done" $LOGS/tune-sole.log && [ -s $DATA/gpt165.sole.jsonl ] \
    && say "sole8 is read by the reference" || say "the reference has not read sole8: $LOGS/tune-sole.log"
else
  say "the reference does not read sole8: no MX_GPTPY or no kept weights"
fi

python3 decide168.py --data $DATA --part dev > $LOGS/decision-dev.txt 2> $LOGS/decision-dev.err \
  || { echo "decide168.py failed: $LOGS/decision-dev.err"; exit 1; }
python3 decide168.py --data $DATA > $LOGS/decision.txt 2> $LOGS/decision.err \
  || { echo "decide168.py failed: $LOGS/decision.err"; exit 1; }
cat $LOGS/decision.txt
say "run168 done"
