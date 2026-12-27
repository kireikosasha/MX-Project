#!/bin/bash
# Stage 181: the question is read apart from the page.  The reader of stage 177 that gets nothing of the two
# readings (blind) still gets the question as the cell read it after the page.  Here the cell reads every question
# apart, in a text of questions with no pages (apart8 of text181.py, made on 27 December before the school texts
# were removed), and a reader of the same shape is taught on the same five school texts with every state at a word
# of the question taken from there (span181.py: apart).  Side by side blind is taught again with another seed
# (again): what a seed alone changes.  The states of the cell on the school texts are those of stage 175 (kept by
# hard links in data/school); on the two texts of the test (alone8, sole8) they are made again with the tables of
# the library -- stage 175 has removed them -- and what the readings gave there is kept in data/cache.  On the dev
# half the readers answer, decide181.py reads the rule of README, and only if the question may be read apart does
# the new reader read the test half.
#
#   MX_ENWIK8, MX_ENWIK9   the paths of enwik8 and enwik9
#   MX_MEMORY              the memory of the 90 MB of enwik8 (cache-standard of stage 114)
#   MX_SMALL=1             a trial: one epoch of 30 blocks, the dev half only, no rule (data-small, logs-small)
E8=${MX_ENWIK8:?the path of enwik8}
E9=${MX_ENWIK9:?the path of enwik9}
MEM=${MX_MEMORY:?the memory of enwik8}
cd "$(dirname "$0")" || exit 1
R=..
M5=../..
KEEP=$M5/colab/cells/enwik8__rotate124-foreign-s256-depth2-dm-256-e33.keep
COUNTS=$R/stage146/data/word-counts.npz
ALONE=$R/stage162/data/alone8
SOLE=$R/stage168/data/sole/sole8
GOLD=$R/stage175/data/gold.json
BLIND=$R/stage177/data/heads/blind.pt
BASE=data   # what the trial and the run both stand on: the text of questions, the states, the schools
BLOGS=logs
if [ "${MX_SMALL:-0}" = 1 ]; then
  DATA=data-small; LOGS=logs-small; EPOCHS=1; TRIAL="--blocks 30"; SMALL="--trial"
else
  DATA=data; LOGS=logs; EPOCHS=5; TRIAL=""; SMALL=""
fi
SCHOOLS=""
CACHES=""
for n in 1 2 3 4 5; do
  SCHOOLS="$SCHOOLS $BASE/school/states/t$n"
  CACHES="$CACHES $BASE/school/cache/t$n.npz"
done
for f in "$E8" "$E9" "$MEM/meta.json" "$KEEP" "$COUNTS" "$ALONE" "$SOLE" "$GOLD" "$BLIND" $CACHES \
         $BASE/apart8 $BASE/apart-probes.jsonl $BASE/cache/alone.npz $BASE/cache/sole.npz \
         $R/stage177/data/answers/dev/blind.alone.jsonl $R/stage177/data/answers/dev/blind.sole.jsonl \
         $R/stage175/data/answers/look.alone.jsonl $R/stage175/data/answers/look.sole.jsonl \
         $R/stage176/data/gpt176.alone.jsonl $R/stage176/data/gpt176.sole.jsonl; do
  [ -s "$f" ] || { echo "$f is not there"; exit 1; }
done
for d in $SCHOOLS; do
  [ -e "$d/done" ] || { echo "the states of the cell are not kept in $d"; exit 1; }
done
grep -q "^  P: " $R/stage177/logs/decision.txt || { echo "stage 177 has no decision"; exit 1; }
mkdir -p $BASE/states $DATA/heads $DATA/answers/dev $LOGS $BLOGS || exit 1
say() { echo "$(date -u +%H:%M:%S) $*"; }
free_gb() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }
disk_mb() { df --output=avail -BM . | tail -1 | tr -dc 0-9; }
gone() {  # gone PATH TAIL...: a folder or a file of this stage is removed, when its path ends as one of the tails
  python3 -c 'import os, shutil, sys
path = os.path.abspath(sys.argv[1])
assert "/stage181/" in path and any(path.endswith(tail) for tail in sys.argv[2:]), path
if os.path.isdir(path):
    shutil.rmtree(path)
elif os.path.exists(path):
    os.remove(path)' "$@"
}
build() {  # build ORDER...: the tables of the library for the three texts
  grep -q "library133 done\|library133 stopped" $BLOGS/tables-$1.log 2>/dev/null && return 0
  OMP_NUM_THREADS=1 python3 $R/stage153/tables153.py --also $BASE/apart8 $ALONE $SOLE -- --enwik8 "$E8" \
    --enwik9 "$E9" --out $BASE/tables --orders "$@" > $BLOGS/tables-$1.log 2>&1
}
tables() {  # all the orders; three builders side by side when the memory lets
  local g k p1 p2 p3
  [ -e $BASE/tables/done ] && return 0
  if [ "$(free_gb)" -ge 12 ]; then
    build 32 24 16 &
    p1=$!
    build 12 &
    p2=$!
    build 8 &
    p3=$!
    wait $p1 $p2 $p3
  fi
  # what is not built yet (the memory was short, or a builder fell) is built alone
  build 32 24 16
  build 12
  build 8
  for g in 32 12 8; do
    grep -q "library133 done\|library133 stopped" $BLOGS/tables-$g.log || { echo "the tables failed: $BLOGS/tables-$g.log"; return 1; }
  done
  for k in 8 12 16 24 32; do
    [ -s $BASE/tables/size-00900/order-$k.pair.npy ] || { echo "no table of order $k in $BASE/tables"; return 1; }
  done
  touch $BASE/tables/done
  say "the tables of the library: $(cat $BASE/tables/size-00900/bytes.txt) bytes of enwik9 counted, $(du -sm $BASE/tables | cut -f1) MB"
}
states() {  # states NAME TEXT: the states of the cell on TEXT
  local name=$1 text=$2
  [ -e $BASE/states/$name/done ] && return 0
  OMP_NUM_THREADS=4 python3 $R/stage139/prepare139.py --text $text --enwik8 "$E8" --source "$MEM" \
    --pairs-from "$KEEP" --cache $BASE/cache-$name > $BLOGS/prepare-$name.log 2>&1 \
    || { echo "prepare139.py failed: $BLOGS/prepare-$name.log"; return 1; }
  OMP_NUM_THREADS=4 python3 $R/stage144/states144.py --keep "$KEEP" --out $BASE/states/$name --text $text \
    --cache $BASE/cache-$name --foreign $BASE/tables/size-00900 --split test > $BLOGS/states-$name.log 2>&1
  [ -e $BASE/states/$name/done ] || { echo "states144.py failed: $BLOGS/states-$name.log"; return 1; }
  gone $BASE/cache-$name /data/cache-apart /data/cache-alone /data/cache-sole || return 1
  say "$name: the states of the cell are kept: $(grep STATES144 $BLOGS/states-$name.log | cut -c1-120)"
}

# the cell reads the questions apart, and the two texts of the test again
if ! { [ -e $BASE/states/apart/done ] && [ -e $BASE/states/alone/done ]; }; then
  [ "$(disk_mb)" -ge "${MX_DISK:-6800}" ] || { echo "only $(disk_mb) MB of disk"; exit 1; }
  tables || exit 1
  states apart $BASE/apart8 || exit 1
  states alone $ALONE || exit 1
fi
if [ ! -e $BASE/states/sole/done ] && [ ! -e $BASE/states/sole.short ]; then
  if [ "$(disk_mb)" -ge "${MX_DISK_SOLE:-4600}" ]; then
    tables || exit 1
    states sole $SOLE || exit 1
  else
    say "the disk is short ($(disk_mb) MB): the page a search found is not read"
    touch $BASE/states/sole.short
  fi
fi
gone $BASE/tables /stage181/data/tables || exit 1
TEXTS=alone
[ -e $BASE/states/sole/done ] && TEXTS="alone sole"
say "the states of the cell: $(du -sm $BASE/states | cut -f1) MB; the texts read: apart $TEXTS"

teach_apart() {  # the reader of stage 177 with nothing of the two readings, the question read apart
  grep -q "SPAN177 teach done" $LOGS/teach-apart.log 2>/dev/null && [ -s $DATA/heads/apart.pt ] && return 0
  OMP_NUM_THREADS=2 python3 span181.py teach --apart $BASE/states/apart --apart-probes $BASE/apart-probes.jsonl \
    --counts $COUNTS --school $SCHOOLS --school-cache $CACHES --dev $BASE/states/alone \
    --dev-cache $BASE/cache/alone.npz --gold $GOLD --attend 24 --epochs $EPOCHS $TRIAL --device cpu \
    --out $DATA/heads/apart.pt > $LOGS/teach-apart.log 2>&1
  grep -q "SPAN177 teach done" $LOGS/teach-apart.log && [ -s $DATA/heads/apart.pt ]
}
teach_again() {  # blind of stage 177 again, another seed
  grep -q "SPAN177 teach done" $LOGS/teach-again.log 2>/dev/null && [ -s $DATA/heads/again.pt ] && return 0
  OMP_NUM_THREADS=2 python3 $R/stage177/span177.py teach --counts $COUNTS --school $SCHOOLS --school-cache $CACHES \
    --dev $BASE/states/alone --dev-cache $BASE/cache/alone.npz --gold $GOLD --attend 24 --blind --seed 1 \
    --epochs $EPOCHS $TRIAL --device cpu --out $DATA/heads/again.pt > $LOGS/teach-again.log 2>&1
  grep -q "SPAN177 teach done" $LOGS/teach-again.log && [ -s $DATA/heads/again.pt ]
}
teach_again &
again=$!
teach_apart
wait $again || true
for name in apart again; do
  grep -q "SPAN177 teach done" $LOGS/teach-$name.log && [ -s $DATA/heads/$name.pt ] \
    || { echo "the teaching failed: $LOGS/teach-$name.log"; exit 1; }
  say "$name: $(grep "SPAN177 teach on" $LOGS/teach-$name.log | sed 's/.*: a third reader/a third reader/' | cut -c1-200)"
  say "$name: $(grep "teach done" $LOGS/teach-$name.log | cut -c1-120)"
done

answer() {  # answer NAME HEAD TEXT apart|page [all]: the dev half, or both halves
  local out=$DATA/answers/dev/$1.$3.jsonl log=$LOGS/read-$1-$3.log part="--part dev"
  if [ "$5" = all ]; then
    out=$DATA/answers/$1.$3.jsonl; log=$LOGS/read-$1-$3-all.log; part=""
  fi
  grep -q "SPAN177 .* reads " $log 2>/dev/null && [ -s $out ] && return 0
  if [ "$4" = apart ]; then
    OMP_NUM_THREADS=1 python3 span181.py read --apart $BASE/states/apart --apart-probes $BASE/apart-probes.jsonl \
      --span $2 --counts $COUNTS --states $BASE/states/$3 --cache $BASE/cache/$3.npz --device cpu --out $out $part \
      > $log 2>&1
  else
    OMP_NUM_THREADS=1 python3 $R/stage177/span177.py read --span $2 --counts $COUNTS --states $BASE/states/$3 \
      --cache $BASE/cache/$3.npz --device cpu --out $out $part > $log 2>&1
  fi
  grep -q "SPAN177 .* reads " $log
}
for text in $TEXTS; do
  answer apart $DATA/heads/apart.pt $text apart &
  r1=$!
  answer again $DATA/heads/again.pt $text page &
  r2=$!
  answer cross $BLIND $text apart &
  r3=$!
  answer blind $BLIND $text page &
  r4=$!
  wait $r1 $r2 $r3 $r4 || true
done
for name in apart again cross blind; do
  for text in $TEXTS; do
    [ -s $DATA/answers/dev/$name.$text.jsonl ] || { echo "the reading failed: $LOGS/read-$name-$text.log"; exit 1; }
  done
done
say "the readers have answered the dev half"

decide() {
  python3 decide181.py --data $DATA --blind-dev $R/stage177/data/answers/dev \
    --blind $R/stage179/data/answers $R/stage177/data/answers --base $R/stage175/data/answers \
    --reference $R/stage176/data --gold $GOLD "$@"
}
if [ "${MX_SMALL:-0}" = 1 ]; then
  decide --trial > $LOGS/decision-dev.txt 2> $LOGS/decision-dev.err || { echo "decide181.py failed: $LOGS/decision-dev.err"; exit 1; }
  cat $LOGS/decision-dev.txt
  say "run181 small done: nothing has read the questions of the test half"
  exit 0
fi
TAKEN=$(decide --choose 2> $LOGS/choose.err | tail -n 1)
case "$TAKEN" in
  none) say "apart is not taken: the test half is not read";;
  apart)
    say "apart is taken: it reads both halves"
    answer apart $DATA/heads/apart.pt alone apart all &
    r1=$!
    if [ "$TEXTS" = "alone sole" ]; then
      answer apart $DATA/heads/apart.pt sole apart all || true
    fi
    wait $r1 || true
    for text in $TEXTS; do
      [ -s $DATA/answers/apart.$text.jsonl ] || { echo "the reading failed: $LOGS/read-apart-$text-all.log"; exit 1; }
    done;;
  *) echo "decide181.py --choose failed: $LOGS/choose.err"; exit 1;;
esac
decide > $LOGS/decision.txt 2> $LOGS/decision.err || { echo "decide181.py failed: $LOGS/decision.err"; exit 1; }
cat $LOGS/decision.txt
say "run181 done"
