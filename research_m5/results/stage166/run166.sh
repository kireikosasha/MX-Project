#!/bin/bash
# Stage 166: the whole device in a school where the place of a question says nothing.  Stage 164 taught only the
# second reader on such a school; its first reading (whole-6) had learnt the hint.  Here both readings are taught on
# one text with the library of 900 MB, twice: on the school text 1 as it is (first-asis, then asis2 on top of it)
# and on the same pages with the questions of every page in a random order (first-shuf, then shuf2).  The first
# readings have the form of whole-6 and its six rounds (stage150/teach150.py, unchanged), the second readers the
# form of three (stage155/reader155.py, unchanged).  Every round and every epoch is chosen by the dev half of the
# questions that stand alone on their pages (alone8 of stage 162).  Both devices read the questions alone (the
# rules) and the pages of find8 of stage 156, where the questions stand as in the school.  Needs the kept states of
# stage 164 (the two texts), of stage 162 (alone8), of stage 156 (find8) and of stage 144 (plain text).  The steps
# can be repeated: what is done is not done again.
#
#   MX_BLOCKS   a trial: so many blocks of the school for a first reading (0: the whole school)
#   MX_ROUNDS   rounds of a first reading (6)
#   MX_EPOCHS   epochs of a second reader (6)
#   MX_DATA, MX_LOGS   data and logs, or data-small and logs-small for a trial
BLOCKS=${MX_BLOCKS:-0}
ROUNDS=${MX_ROUNDS:-6}
EPOCHS=${MX_EPOCHS:-6}
DATA=${MX_DATA:-data}
LOGS=${MX_LOGS:-logs}
cd "$(dirname "$0")" || exit 1
case "$DATA:$LOGS" in data:logs|data-small:logs-small) ;; *) echo "unknown folders $DATA $LOGS"; exit 1;; esac
R=..
M5=../..
LIKE=$M5/colab/pointers/whole-6.pt
FORM="--search --start 3 --prefix --relative"
COUNTS=$R/stage146/data/word-counts.npz
TEXTS=$R/stage164/data
FIND=$R/stage156/data
ALONE=$R/stage162/data
PLAIN=$R/stage144/data/states/plain
DEVPROBES=$TEXTS/alone-dev-probes.jsonl
for f in "$LIKE" "$COUNTS" "$DEVPROBES" "$FIND/find-probes.jsonl" "$ALONE/alone-probes.jsonl" \
         "$ALONE/ll/five.alone.npy" "$FIND/ll/five.find.npy" "$TEXTS/ll/asis.alone.npy" "$TEXTS/ll/shuf.alone.npy" \
         "$TEXTS/ll/asis.find.npy" "$TEXTS/ll/shuf.find.npy" "$TEXTS/ll/whole-6.alone.npy" \
         "$TEXTS/heads/asis.pt" "$TEXTS/heads/shuf.pt"; do
  [ -s "$f" ] || { echo "$f is not there"; exit 1; }
done
for s in $PLAIN $FIND/states/find $ALONE/states/alone $TEXTS/states/asis $TEXTS/states/shuf; do
  [ -e $s/done ] || { echo "the kept states $s are not there"; exit 1; }
done
mkdir -p $DATA/ll $DATA/cache $DATA/heads $LOGS || exit 1
say() { echo "$(date -u +%H:%M:%S) $*"; }
TRIAL=""
[ "$BLOCKS" != 0 ] && TRIAL="--blocks $BLOCKS"

# the first readings: from scratch, each in its text, the two side by side (two threads each)
first() {  # first NAME
  grep -q "TEACH150 teach done" $LOGS/teach-first-$1.log 2>/dev/null && [ -s $DATA/heads/first-$1.pt ] && return 0
  OMP_NUM_THREADS=2 python3 $R/stage150/teach150.py --counts $COUNTS --like $LIKE $FORM --plain $PLAIN \
    --school $TEXTS/states/$1 --dev $ALONE/states/alone --probes $DEVPROBES --epochs $ROUNDS $TRIAL \
    --head $DATA/heads/first-$1.pt > $LOGS/teach-first-$1.log 2>&1
  grep -q "TEACH150 teach done" $LOGS/teach-first-$1.log
}
first asis &
f1=$!
first shuf &
f2=$!
wait $f1 $f2 || true
for name in asis shuf; do
  first $name || { echo "the first reading failed: $LOGS/teach-first-$name.log"; exit 1; }
  say "first-$name is taught: $(grep "teach done" $LOGS/teach-first-$name.log | cut -c1-170)"
done

# what each first reading gives is kept: its school, the questions alone, a piece of plain text
collect() {  # collect NAME TEXT STATES [--share S]
  local name=$1 text=$2 states=$3
  shift 3
  grep -q "POINT148 collect " $LOGS/collect-$name-$text.log 2>/dev/null && [ -s $DATA/cache/$name-$text.npz ] && return 0
  OMP_NUM_THREADS=1 python3 $R/stage148/point148.py collect --first $DATA/heads/first-$name.pt --counts $COUNTS \
    --states $states --out $DATA/cache/$name-$text.npz "$@" > $LOGS/collect-$name-$text.log 2>&1
  grep -q "POINT148 collect " $LOGS/collect-$name-$text.log
}
taught() { grep -q "READER153 teach done" $LOGS/teach-${1}2.log 2>/dev/null && [ -s $DATA/heads/${1}2.pt ]; }
for name in asis shuf; do
  taught $name && continue
  collect $name school $TEXTS/states/$name &
  c1=$!
  collect $name alone $ALONE/states/alone &
  c2=$!
  collect $name plain $PLAIN --share 0.3 &
  c3=$!
  wait $c1 $c2 $c3 || true
  for text in school alone plain; do
    [ -s $DATA/cache/$name-$text.npz ] || { echo "the first reading of $text is not kept: $LOGS/collect-$name-$text.log"; exit 1; }
  done
done
say "what the first readings give is kept"

# the second readers: each on its first reading, in its text; the epoch is chosen by the questions alone
for name in asis shuf; do
  taught $name || OMP_NUM_THREADS=4 python3 $R/stage155/reader155.py --first $DATA/heads/first-$name.pt \
    --counts $COUNTS --school $TEXTS/states/$name --school-cache $DATA/cache/$name-school.npz \
    --plain $PLAIN --plain-cache $DATA/cache/$name-plain.npz --dev $ALONE/states/alone \
    --dev-cache $DATA/cache/$name-alone.npz --probes $DEVPROBES --out $DATA/heads/${name}2.pt --hidden 128 \
    --attend 0 --epochs $EPOCHS --device cpu > $LOGS/teach-${name}2.log 2>&1
  taught $name || { echo "the teaching failed: $LOGS/teach-${name}2.log"; exit 1; }
  say "${name}2 is taught: $(grep "teach done" $LOGS/teach-${name}2.log | cut -c1-160)"
done
# what was kept of the first readings is not needed any more: the disk is short
python3 -c 'import os, shutil, sys
path = os.path.abspath(sys.argv[1])
assert (path.endswith("/stage166/data/cache") or path.endswith("/stage166/data-small/cache")) and os.path.isdir(path)
shutil.rmtree(path)' $DATA/cache

# the readings: both devices on the questions alone and on the pages of find8; the first readings alone on alone8
read2() {  # read2 NAME TEXT STATES
  grep -q "POINT148 .* reads " $LOGS/read-${1}2-$2.log 2>/dev/null && [ -s $DATA/ll/${1}2.$2.npy ] && return 0
  OMP_NUM_THREADS=1 python3 $R/stage148/point148.py read --first $DATA/heads/first-$1.pt --again $DATA/heads/${1}2.pt \
    --counts $COUNTS --states $3 --out $DATA/ll/${1}2.$2.npy > $LOGS/read-${1}2-$2.log 2>&1
  grep -q "POINT148 .* reads " $LOGS/read-${1}2-$2.log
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
for pair in asis2.alone shuf2.alone asis2.find shuf2.find; do
  [ -s $DATA/ll/$pair.npy ] || { echo "the reading failed: $pair"; exit 1; }
done
read1() {  # read1 NAME
  grep -q "POINT146 .* reads " $LOGS/read-first-$1-alone.log 2>/dev/null && [ -s $DATA/ll/first-$1.alone.npy ] && return 0
  OMP_NUM_THREADS=2 python3 $R/stage146/point146.py read --counts $COUNTS --states $ALONE/states/alone \
    --head $DATA/heads/first-$1.pt --out $DATA/ll/first-$1.alone.npy > $LOGS/read-first-$1-alone.log 2>&1
  grep -q "POINT146 .* reads " $LOGS/read-first-$1-alone.log
}
read1 asis &
q1=$!
read1 shuf &
q2=$!
wait $q1 $q2 || true
for name in asis shuf; do
  [ -s $DATA/ll/first-$name.alone.npy ] || { echo "the first reading failed: $LOGS/read-first-$name-alone.log"; exit 1; }
done
say "the real questions are read"

OMP_NUM_THREADS=4 python3 decide166.py --data $DATA --part dev > $LOGS/decision-dev.txt 2> $LOGS/decision-dev.err \
  || { echo "decide166.py failed: $LOGS/decision-dev.err"; exit 1; }
OMP_NUM_THREADS=4 python3 decide166.py --data $DATA > $LOGS/decision.txt 2> $LOGS/decision.err \
  || { echo "decide166.py failed: $LOGS/decision.err"; exit 1; }
cat $LOGS/decision.txt
say "run166 done"
