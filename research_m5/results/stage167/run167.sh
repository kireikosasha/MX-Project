#!/bin/bash
# Stage 167: the law of a school without a teacher.  Stage 163: a second reader taught on questions made by a
# program (cross8) and then on a sixteenth of a school text of questions of people writes more answers than one
# taught on the sixteenth alone.  Here, in the way of stage 164 (one text, the library of 900 MB, the first reading
# whole-6, the epoch chosen by the dev half of the questions that stand alone on their pages):
#   full                the whole school text 1 from nothing (the recipe of asis of stage 164, taught again)
#   few16, few4         a sixteenth and a quarter of it from nothing
#   crossq, crossw      a quarter of cross8 and the whole of it, no question of a person in the school
#   then16, then4, then1   begin from crossw, then the sixteenth, the quarter, the whole text
#   thenq16             begins from crossq, then the sixteenth
# and, after the rules are printed, with no rule: few64, then64 (a sixty-fourth), crossh (a half of cross8) and
# thenh16.  All read the test half of the questions alone (alone8 of stage 162); full and then1 read find8 too.
# The steps can be repeated: what is done is not done again.
#
#   MX_SMALL=1   a check: small parts of every school, one epoch, nothing reads the test half (folders data-small
#                and logs-small; the first reading of alone8 is kept in data/cache, the run takes it from there)
cd "$(dirname "$0")" || exit 1
R=..
M5=../..
FIRST=$M5/colab/pointers/whole-6.pt
COUNTS=$R/stage146/data/word-counts.npz
CROSS=$R/stage163/data/states/cross
SCHOOL=$R/stage164/data/states/asis
DEVPROBES=$R/stage164/data/alone-dev-probes.jsonl
FIND=$R/stage156/data
ALONE=$R/stage162/data
PLAIN=$R/stage144/data/states/plain
if [ "${MX_SMALL:-0}" = 1 ]; then
  DATA=data-small; LOGS=logs-small; EPOCHS=1
  WHOLE=0.03; QUARTER=0.02; HALF=0.025; SIXTEENTH=0.02; SIXTYFOURTH=0.015; PLAINSHARE=0.03
else
  DATA=data; LOGS=logs; EPOCHS=6
  WHOLE=1; QUARTER=0.25; HALF=0.5; SIXTEENTH=0.0625; SIXTYFOURTH=0.015625; PLAINSHARE=0.3
fi
for f in "$FIRST" "$COUNTS" "$DEVPROBES" "$FIND/find-probes.jsonl" "$ALONE/alone-probes.jsonl" \
         "$ALONE/ll/five.alone.npy" "$R/stage164/data/ll/asis.alone.npy" "$R/stage164/data/ll/asis.find.npy" \
         "$R/stage164/data/ll/whole-6.alone.npy" "$R/stage163/data/ll/few.alone.npy" \
         "$R/stage163/data/ll/then.alone.npy" "$R/stage163/reader163.py"; do
  [ -s "$f" ] || { echo "$f is not there"; exit 1; }
done
for s in $PLAIN $CROSS $SCHOOL $FIND/states/find $ALONE/states/alone; do
  [ -e $s/done ] || { echo "the kept states $s are not there"; exit 1; }
done
mkdir -p data/cache $DATA/ll $DATA/cache $DATA/heads $LOGS || exit 1
say() { echo "$(date -u +%H:%M:%S) $*"; }
CACHE_ALONE=data/cache/alone.npz

collect() {  # collect NAME STATES SHARE: the first reading of a part of the blocks of a text
  local out=$DATA/cache/$1.npz log=$LOGS/collect-$1.log
  if [ "$1" = alone ]; then  # kept once, by the check or by the run
    out=$CACHE_ALONE
    [ -s $out ] && grep -qs "POINT148 collect " logs/collect-alone.log logs-small/collect-alone.log && return 0
  fi
  grep -q "POINT148 collect " $log 2>/dev/null && [ -s $out ] && return 0
  OMP_NUM_THREADS=1 python3 $R/stage148/point148.py collect --first $FIRST --counts $COUNTS --states $2 \
    --out $out --share $3 > $log 2>&1
  grep -q "POINT148 collect " $log
}
several() {  # several NAME:STATES:SHARE ...: side by side, at most three
  local pids="" item
  for item in "$@"; do
    IFS=: read -r name states share <<< "$item"
    collect $name $states $share &
    pids="$pids $!"
  done
  wait $pids || true
}
several alone:$ALONE/states/alone:1 school1:$SCHOOL:$WHOLE crossw:$CROSS:$WHOLE
several plain:$PLAIN:$PLAINSHARE crossq:$CROSS:$QUARTER school4:$SCHOOL:$QUARTER
several school16:$SCHOOL:$SIXTEENTH
for text in school1 crossw plain crossq school4 school16; do
  [ -s $DATA/cache/$text.npz ] || { echo "the first reading of $text is not kept: $LOGS/collect-$text.log"; exit 1; }
done
[ -s $CACHE_ALONE ] || { echo "the first reading of alone8 is not kept: $LOGS/collect-alone.log"; exit 1; }
say "the first readings are kept"

teach() {  # teach NAME STATES CACHE [--start HEAD]: the epoch is chosen by the dev half of the questions alone
  local name=$1 states=$2 cache=$3
  shift 3
  grep -q "READER153 teach done" $LOGS/teach-$name.log 2>/dev/null && [ -s $DATA/heads/$name.pt ] && return 0
  OMP_NUM_THREADS=4 python3 $R/stage163/reader163.py "$@" --first $FIRST --counts $COUNTS \
    --school $states --school-cache $DATA/cache/$cache.npz \
    --plain $PLAIN --plain-cache $DATA/cache/plain.npz --dev $ALONE/states/alone --dev-cache $CACHE_ALONE \
    --probes $DEVPROBES --out $DATA/heads/$name.pt --hidden 128 --attend 0 --epochs $EPOCHS --device cpu \
    > $LOGS/teach-$name.log 2>&1
  grep -q "READER153 teach done" $LOGS/teach-$name.log
}
taught() {  # taught NAME [the head it must have begun from]
  grep -q "READER153 teach done" $LOGS/teach-$1.log 2>/dev/null && [ -s $DATA/heads/$1.pt ] \
    || { echo "the teaching failed: $LOGS/teach-$1.log"; exit 1; }
  if [ -n "$2" ]; then
    grep -q "READER163: the reader begins from $2.pt" $LOGS/teach-$1.log || { echo "$1 did not begin from $2"; exit 1; }
  elif grep -q "READER163: the reader begins" $LOGS/teach-$1.log; then
    echo "$1 did not begin from nothing"; exit 1
  fi
  say "$1 is taught: $(grep "teach done" $LOGS/teach-$1.log | cut -c1-150)"
}
teach crossq $CROSS crossq; taught crossq
teach crossw $CROSS crossw; taught crossw
teach few16 $SCHOOL school16; taught few16
teach then16 $SCHOOL school16 --start $DATA/heads/crossw.pt; taught then16 crossw
teach thenq16 $SCHOOL school16 --start $DATA/heads/crossq.pt; taught thenq16 crossq
teach few4 $SCHOOL school4; taught few4
teach then4 $SCHOOL school4 --start $DATA/heads/crossw.pt; taught then4 crossw
teach full $SCHOOL school1; taught full
teach then1 $SCHOOL school1 --start $DATA/heads/crossw.pt; taught then1 crossw

read2() {  # read2 NAME TEXT STATES
  grep -q "POINT148 .* reads " $LOGS/read-$1-$2.log 2>/dev/null && [ -s $DATA/ll/$1.$2.npy ] && return 0
  OMP_NUM_THREADS=1 python3 $R/stage148/point148.py read --first $FIRST --again $DATA/heads/$1.pt \
    --counts $COUNTS --states $3 --out $DATA/ll/$1.$2.npy > $LOGS/read-$1-$2.log 2>&1
  grep -q "POINT148 .* reads " $LOGS/read-$1-$2.log
}
four() {  # four NAME.TEXT ...: side by side, at most four
  local pids="" pair name text states
  for pair in "$@"; do
    name=${pair%.*}; text=${pair#*.}
    states=$ALONE/states/alone
    [ "$text" = find ] && states=$FIND/states/find
    read2 $name $text $states &
    pids="$pids $!"
  done
  wait $pids || true
  for pair in "$@"; do
    [ -s $DATA/ll/$pair.npy ] || { echo "the reading failed: $pair"; exit 1; }
  done
}
decide() {
  OMP_NUM_THREADS=4 python3 decide167.py --data $DATA > $LOGS/decision.txt 2> $LOGS/decision.err \
    || { echo "decide167.py failed: $LOGS/decision.err"; exit 1; }
}
if [ "${MX_SMALL:-0}" = 1 ]; then
  say "run167 small done: the readings and the count are not made in a check"
  exit 0
fi
four full.alone then1.alone few4.alone then4.alone
four few16.alone then16.alone thenq16.alone then1.find
say "the real questions are read"
decide
cat $LOGS/decision.txt
say "the rules are printed"

# With no rule, after the rules: a sixty-fourth of the school text, a half of cross8, find8 for full.
several school64:$SCHOOL:$SIXTYFOURTH crossh:$CROSS:$HALF
for text in school64 crossh; do
  [ -s $DATA/cache/$text.npz ] || { echo "the first reading of $text is not kept: $LOGS/collect-$text.log"; exit 1; }
done
teach crossh $CROSS crossh; taught crossh
teach thenh16 $SCHOOL school16 --start $DATA/heads/crossh.pt; taught thenh16 crossh
teach few64 $SCHOOL school64; taught few64
teach then64 $SCHOOL school64 --start $DATA/heads/crossw.pt; taught then64 crossw
four few64.alone then64.alone thenh16.alone full.find
cp $LOGS/decision.txt $LOGS/decision-rules.txt
decide
sed -n '/^With no rule, after the rules/,$p' $LOGS/decision.txt
python3 -c 'import os, shutil, sys
path = os.path.abspath(sys.argv[1])
assert path.endswith("/stage167/data/cache") and os.path.isdir(path)
shutil.rmtree(path)' $DATA/cache
say "run167 done"
