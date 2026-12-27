#!/bin/bash
# Stage 177: what the third reading stands on.  The reader stage 175 took (span or look: the base) is taught again
# four times, each time with one thing changed (span177.py; on a processor it does what span175.py does):
#   blind   nothing of the first and the second reading is given to it (what the first reading asked with, the
#           weights the two readings gave the words); the states of the cell and the numbers of the search stay;
#   first   only the questions that stand first under their pages are taught (the layout of a question alone);
#   random  as many questions of every school, taken at random;
#   deep    two layers instead of one.
# Each gives its answers to the dev half of the questions alone and of the questions under the page a search found;
# decide177.py reads the rules of README there.  Only a reader that is better than the base on the dev half by the
# threshold is taken, and only it reads the test half.  The states of the cell and what the two readings gave are
# those stage 175 kept (MX_KEEP_STATES=1); nothing is made again.
#
#   MX_SMALL=1   a trial: 30 blocks and one epoch for each reader, in data-small and logs-small; no rule is decided
cd "$(dirname "$0")" || exit 1
R=..
B=$R/stage175/data
COUNTS=$R/stage146/data/word-counts.npz
if [ "${MX_SMALL:-0}" = 1 ]; then
  DATA=data-small; LOGS=logs-small; EPOCHS=1; TRIAL="--blocks 30"; SMALL="--trial"
else
  DATA=data; LOGS=logs; EPOCHS=5; TRIAL=""; SMALL=""
fi
[ -s $R/stage175/logs/decision.txt ] || { echo "stage 175 has no decision"; exit 1; }
BASE=$(grep -o "the reader taken is [a-z]*" $R/stage175/logs/decision.txt | head -n 1 | sed 's/.* //')
case "$BASE" in
  span) SHAPE="";;
  look) SHAPE="--attend 24";;
  *) echo "stage 175 took no reader"; exit 1;;
esac
PROBES="$R/stage164/data/shuf-probes.jsonl"
SCHOOLS=""
CACHES=""
for n in 1 2 3 4 5; do
  SCHOOLS="$SCHOOLS $B/states/t$n"
  CACHES="$CACHES $B/cache/t$n.npz"
  [ $n = 1 ] || PROBES="$PROBES $R/stage168/data/t$n/shuf-probes.jsonl"
done
for f in $COUNTS $B/gold.json $B/heads/$BASE.pt $B/answers/$BASE.alone.jsonl $B/answers/$BASE.sole.jsonl $CACHES \
         $B/cache/alone.npz $B/cache/sole.npz $PROBES; do
  [ -s "$f" ] || { echo "$f is not there"; exit 1; }
done
for d in $SCHOOLS $B/states/alone $B/states/sole; do
  [ -e "$d/done" ] || { echo "the states of the cell are not kept in $d"; exit 1; }
done
mkdir -p $DATA/heads $DATA/answers/dev $LOGS || exit 1
say() { echo "$(date -u +%H:%M:%S) $*"; }
say "the base is the reader stage 175 took: $BASE"

teach() {  # teach NAME ARGS...: the base with one thing changed
  local name=$1
  shift
  grep -q "SPAN177 teach done" $LOGS/teach-$name.log 2>/dev/null && [ -s $DATA/heads/$name.pt ] && return 0
  OMP_NUM_THREADS=2 python3 span177.py teach --counts $COUNTS --school $SCHOOLS --school-cache $CACHES \
    --dev $B/states/alone --dev-cache $B/cache/alone.npz --gold $B/gold.json --epochs $EPOCHS $TRIAL --device cpu \
    --out $DATA/heads/$name.pt $SHAPE "$@" > $LOGS/teach-$name.log 2>&1
  grep -q "SPAN177 teach done" $LOGS/teach-$name.log && [ -s $DATA/heads/$name.pt ]
}
teach deep --layers 2 &
deep=$!
teach blind --blind
teach first --pick first --school-probes $PROBES
teach random --pick random --school-probes $PROBES
wait $deep || true
for name in blind first random deep; do
  grep -q "SPAN177 teach done" $LOGS/teach-$name.log && [ -s $DATA/heads/$name.pt ] \
    || { echo "the teaching failed: $LOGS/teach-$name.log"; exit 1; }
  say "$name: $(grep "SPAN177 teach on" $LOGS/teach-$name.log | sed 's/.*: a third reader/a third reader/' | cut -c1-200)"
  say "$name: $(grep "teach done" $LOGS/teach-$name.log | cut -c1-120)"
done

answer() {  # answer NAME TEXT [all]: the dev half, or both halves
  local out=$DATA/answers/dev/$1.$2.jsonl log=$LOGS/read-$1-$2.log part="--part dev"
  if [ "$3" = all ]; then
    out=$DATA/answers/$1.$2.jsonl; log=$LOGS/read-$1-$2-all.log; part=""
  fi
  grep -q "SPAN177 .* reads " $log 2>/dev/null && [ -s $out ] && return 0
  OMP_NUM_THREADS=1 python3 span177.py read --span $DATA/heads/$1.pt --counts $COUNTS --states $B/states/$2 \
    --cache $B/cache/$2.npz --device cpu --out $out $part > $log 2>&1
  grep -q "SPAN177 .* reads " $log
}
for text in alone sole; do
  answer blind $text &
  r1=$!
  answer first $text &
  r2=$!
  answer random $text &
  r3=$!
  answer deep $text &
  r4=$!
  wait $r1 $r2 $r3 $r4 || true
done
for name in blind first random deep; do
  for text in alone sole; do
    [ -s $DATA/answers/dev/$name.$text.jsonl ] || { echo "the reading failed: $LOGS/read-$name-$text.log"; exit 1; }
  done
done
say "the four readers have answered the dev half"

if [ "${MX_SMALL:-0}" = 1 ]; then
  python3 decide177.py --data $DATA --base $BASE --base-data $B --gold $B/gold.json --trial \
    > $LOGS/decision-dev.txt 2> $LOGS/decision-dev.err || { echo "decide177.py failed: $LOGS/decision-dev.err"; exit 1; }
  cat $LOGS/decision-dev.txt
  say "run177 small done: nothing has read the questions of the test half"
  exit 0
fi
TAKEN=$(python3 decide177.py --data $DATA --base $BASE --base-data $B --gold $B/gold.json --choose 2> $LOGS/choose.err | tail -n 1)
case "$TAKEN" in
  none) say "no reader is taken: the test half is not read";;
  blind|first|random|deep)
    say "$TAKEN is taken: it reads both halves"
    answer $TAKEN alone all &
    r1=$!
    answer $TAKEN sole all &
    r2=$!
    wait $r1 $r2 || true
    for text in alone sole; do
      [ -s $DATA/answers/$TAKEN.$text.jsonl ] || { echo "the reading failed: $LOGS/read-$TAKEN-$text-all.log"; exit 1; }
    done;;
  *) echo "decide177.py --choose failed: $LOGS/choose.err"; exit 1;;
esac
python3 decide177.py --data $DATA --base $BASE --base-data $B --gold $B/gold.json > $LOGS/decision.txt 2> $LOGS/decision.err \
  || { echo "decide177.py failed: $LOGS/decision.err"; exit 1; }
cat $LOGS/decision.txt
say "run177 done"
