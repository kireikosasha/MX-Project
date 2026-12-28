#!/bin/bash
# Stage 205: whose states carry the breadth.  The device is a frozen cell and a small reader over its states.  Here
# the cell is replaced by a small BERT that nobody taught to answer (the pre-trained weights as they are, frozen):
# enc205.py keeps its states where states144.py keeps the states of the cell (a page is read without the questions
# under it, a question after its page, no word sees the answer after it), a reader of the shape of blind is
# taught over them exactly as blind was (span177.py teach --attend 24 --blind, the five school texts, five epochs,
# the epoch chosen by the dev half of the questions alone), and answers the questions of SQuAD alone under their
# pages and the questions of the five other sets of stage 188.  decide205.py reads the rules of README next to the
# answers of the device (blind over the cell dm-256).  No table of the library and no cell is needed.
#
#   MX_SQUAD     the folder with train-v1.1.json and dev-v1.1.json (the school texts 2..5 are made again)
#   MX_GPTPY     a python with transformers
#   MX_BERT      the folder of the pre-trained net (config.json, the weights, vocab.txt)
#   MX_DISK      MB of disk the states need (default 9000)
#   MX_SMALL=1   a trial on the first 400000 bytes of the texts: one school text, 30 blocks of one epoch, the dev
#                parts only, all in data-small and logs-small; no rule is read
SQUAD=${MX_SQUAD:?the folder with the files of SQuAD}
PY=${MX_GPTPY:?a python with transformers}
BERT=${MX_BERT:?the folder of the pre-trained net}
cd "$(dirname "$0")" || exit 1
R=..
COUNTS=$R/stage146/data/word-counts.npz
GOLD=$R/stage175/data/gold.json
OTHER=$R/stage188/data
WIDE=$R/stage199/data/answers    # blind.alone.jsonl, blind.o1.jsonl, blind.o2.jsonl: the device over the cell
NAME=tiny
TEXTS=data   # the school texts 2..5, made again
if [ "${MX_SMALL:-0}" = 1 ]; then
  DATA=data-small; LOGS=logs-small; EPOCHS=1; BLOCKS="--blocks 30"; PART="--part dev"; TRIAL="--trial"
  BYTES=400000; SCHOOL="t1"
else
  DATA=data; LOGS=logs; EPOCHS=5; BLOCKS=""; PART=""; TRIAL=""; BYTES=0; SCHOOL="t1 t2 t3 t4 t5"
fi
for f in "$COUNTS" "$GOLD" "$BERT/config.json" "$BERT/vocab.txt" "$SQUAD/train-v1.1.json" "$SQUAD/dev-v1.1.json" \
         "$R/stage164/data/shuf8" "$R/stage164/data/shuf-probes.jsonl" "$R/stage162/data/alone8" \
         "$R/stage162/data/alone-probes.jsonl" "$OTHER/other8-1" "$OTHER/other8-2" "$OTHER/other-probes-1.jsonl" \
         "$OTHER/other-probes-2.jsonl" "$OTHER/gold.json" "$WIDE/blind.alone.jsonl" "$WIDE/blind.o1.jsonl" \
         "$WIDE/blind.o2.jsonl" "$R/stage145/data/school8" "$R/stage145/data/school-probes.jsonl" \
         "$R/stage139/data/probes.jsonl" "$R/stage186/logs/check-agree.log"; do
  [ -s "$f" ] || { echo "$f is not there"; exit 1; }
done
grep -q "FREE186 agree: the same answer at" $R/stage186/logs/check-agree.log \
  || { echo "the check of the collect without pointers (stage 186) has not passed"; exit 1; }
for n in 2 3 4 5; do
  [ -s $R/stage168/data/t$n/shuf-probes.jsonl ] || { echo "the probes of the school text $n are not there"; exit 1; }
done
mkdir -p $TEXTS $DATA/states $DATA/cache $DATA/heads $DATA/answers $DATA/probes $LOGS || exit 1
say() { echo "$(date -u +%H:%M:%S) $*"; }
disk_mb() { df --output=avail -BM . | tail -1 | tr -dc 0-9; }
gone() {  # gone PATH TAIL...: a folder or a file of this stage is removed, when its path ends as one of the tails
  python3 -c 'import os, shutil, sys
path = os.path.abspath(sys.argv[1])
assert "/stage205/" in path and any(path.endswith(tail) for tail in sys.argv[2:]), path
if os.path.isdir(path):
    shutil.rmtree(path)
elif os.path.exists(path):
    os.remove(path)' "$@"
}
text_of() {  # text_of NAME: the text
  case "$1" in
    t1) echo "$R/stage164/data/shuf8";;
    alone) echo "$R/stage162/data/alone8";;
    o1) echo "$OTHER/other8-1";;
    o2) echo "$OTHER/other8-2";;
    *) echo "$TEXTS/$1/shuf8";;
  esac
}
all_probes_of() {  # all_probes_of NAME: where the answers stand in the whole text
  case "$1" in
    t1) echo "$R/stage164/data/shuf-probes.jsonl";;
    alone) echo "$R/stage162/data/alone-probes.jsonl";;
    o1) echo "$OTHER/other-probes-1.jsonl";;
    o2) echo "$OTHER/other-probes-2.jsonl";;
    *) echo "$TEXTS/$1/shuf-probes.jsonl";;
  esac
}
probes_of() {  # probes_of NAME: the answers a reader is asked for; in a trial those of the first bytes of the text
  if [ $BYTES = 0 ]; then
    all_probes_of $1
  else
    echo "$DATA/probes/$1.jsonl"
  fi
}
taught() { grep -q "SPAN177 teach done" $LOGS/teach-$NAME.log 2>/dev/null && [ -s $DATA/heads/$NAME.pt ]; }

# 1. the school texts 2..5, made again as stage 175 made them (the same as in stage 168); the run only
if [ $BYTES = 0 ] && ! taught; then
  texts_there() { for n in 2 3 4 5; do [ -s $TEXTS/t$n/shuf8 ] && [ -s $TEXTS/t$n/shuf-probes.jsonl ] || return 1; done; }
  if ! texts_there; then
    grep -q "^more schools: " $LOGS/text151.log 2>/dev/null && [ -d $TEXTS/school ] || python3 -I $R/stage151/text151.py \
      --train "$SQUAD/train-v1.1.json" --dev "$SQUAD/dev-v1.1.json" --taken $R/stage139/data/probes.jsonl \
      --school $R/stage145/data/school8 --probes $R/stage145/data/school-probes.jsonl --out $TEXTS/school \
      > $LOGS/text151.log 2>&1 || { echo "text151.py failed: $LOGS/text151.log"; exit 1; }
    for n in 2 3 4 5; do
      grep -q "^shuf8: " $LOGS/text-$n.log 2>/dev/null && [ -s $TEXTS/t$n/shuf8 ] || python3 -I $R/stage164/text164.py \
        --school $TEXTS/school/school8-$n --probes $TEXTS/school/school-probes-$n.jsonl --out $TEXTS/t$n \
        > $LOGS/text-$n.log 2>&1 || { echo "text164.py failed: $LOGS/text-$n.log"; exit 1; }
      cmp -s $TEXTS/t$n/shuf-probes.jsonl $R/stage168/data/t$n/shuf-probes.jsonl \
        || { echo "the school text $n is not the text of stage 168"; exit 1; }
    done
    gone $TEXTS/school /stage205/data/school || exit 1
    say "the school texts 2..5 are made again, the same as in stage 168"
  fi
fi

# 2. the frozen net reads a text; what a reader takes of it is kept with no pointer
states() {  # states NAME
  local name=$1
  [ -e $DATA/states/$name/done ] && return 0
  MX_RESULTS=$R OMP_NUM_THREADS=4 $PY -I enc205.py states --model "$BERT" --text "$(text_of $name)" \
    --probes "$(all_probes_of $name)" --out $DATA/states/$name --layers both --bytes $BYTES \
    > $LOGS/states-$name.log 2>&1
  [ -e $DATA/states/$name/done ] || { echo "enc205.py failed: $LOGS/states-$name.log"; return 1; }
  say "$name: $(grep "ENC205 " $LOGS/states-$name.log | sed 's/.*ENC205 //' | cut -c1-230)"
}
collect() {  # collect NAME
  local name=$1
  grep -q "FREE186 collect " $LOGS/collect-$name.log 2>/dev/null && [ -s $DATA/cache/$name.npz ] && return 0
  if [ $BYTES != 0 ]; then
    python3 -c 'import json, sys
limit = int(sys.argv[3]) - 2000
with open(sys.argv[1]) as fh, open(sys.argv[2], "w") as out:
    out.writelines(line for line in fh if (lambda p: p["at"] + p["length"] < limit)(json.loads(line)))' \
      "$(all_probes_of $name)" $DATA/probes/$name.jsonl $BYTES || return 1
  fi
  OMP_NUM_THREADS=1 python3 $R/stage186/free186.py collect --prefix --relative --counts $COUNTS \
    --states $DATA/states/$name --probes "$(probes_of $name)" --out $DATA/cache/$name.npz \
    > $LOGS/collect-$name.log 2>&1
  grep -q "FREE186 collect " $LOGS/collect-$name.log && [ -s $DATA/cache/$name.npz ] \
    || { echo "free186.py collect failed: $LOGS/collect-$name.log"; return 1; }
  say "$name: $(grep "FREE186 collect " $LOGS/collect-$name.log | sed 's/.*FREE186 collect //' | cut -c1-150)"
}
if ! taught; then
  [ $BYTES != 0 ] || [ "$(disk_mb)" -ge "${MX_DISK:-9000}" ] || [ -e $DATA/states/t5/done ] \
    || { echo "only $(disk_mb) MB of disk for the states"; exit 1; }
  t0=$(date +%s)
  for name in $SCHOOL alone; do
    states $name || exit 1
  done
  say "the net has read the school and the questions alone: $(( ($(date +%s) - t0) / 60 )) minutes," \
    "$(du -sm $DATA/states | cut -f1) MB of states"
  for name in $SCHOOL alone; do
    collect $name || exit 1
  done
fi

# 3. a reader of the shape of blind over the states of the net, taught as blind was
if ! taught; then
  schools=""; caches=""
  for name in $SCHOOL; do
    schools="$schools $DATA/states/$name"
    caches="$caches $DATA/cache/$name.npz"
  done
  OMP_NUM_THREADS=4 python3 $R/stage177/span177.py teach --counts $COUNTS --school $schools --school-cache $caches \
    --dev $DATA/states/alone --dev-cache $DATA/cache/alone.npz --gold $GOLD --epochs $EPOCHS $BLOCKS \
    --device cpu --out $DATA/heads/$NAME.pt --attend 24 --blind > $LOGS/teach-$NAME.log 2>&1
  taught || { echo "the teaching failed: $LOGS/teach-$NAME.log"; exit 1; }
fi
say "$(grep "SPAN177 teach on" $LOGS/teach-$NAME.log | sed 's/.*: a third reader/a third reader/' | cut -c1-200)"
grep "^epoch " $LOGS/teach-$NAME.log | cut -c1-200 | while read -r line; do say "$line"; done
say "$(grep "teach done" $LOGS/teach-$NAME.log | sed 's/.*SPAN177 //' | cut -c1-150)"

# 4. the school is over: its states go, the net reads the questions of the five other sets
if [ $BYTES = 0 ]; then
  for name in $SCHOOL; do
    gone $DATA/states/$name /data/states/t1 /data/states/t2 /data/states/t3 /data/states/t4 /data/states/t5 || exit 1
  done
fi
for name in alone o1 o2; do
  states $name || exit 1
  collect $name || exit 1
done

# 5. the answers
answer() {  # answer TEXT
  grep -q "SPAN177 $NAME.pt reads " $LOGS/read-$NAME-$1.log 2>/dev/null && [ -s $DATA/answers/$NAME.$1.jsonl ] && return 0
  OMP_NUM_THREADS=1 python3 $R/stage177/span177.py read --span $DATA/heads/$NAME.pt --counts $COUNTS \
    --states $DATA/states/$1 --cache $DATA/cache/$1.npz --device cpu --out $DATA/answers/$NAME.$1.jsonl \
    $PART > $LOGS/read-$NAME-$1.log 2>&1
  grep -q "SPAN177 $NAME.pt reads " $LOGS/read-$NAME-$1.log && [ -s $DATA/answers/$NAME.$1.jsonl ]
}
answer alone &
a1=$!
answer o1 &
a2=$!
answer o2 &
a3=$!
wait $a1 $a2 $a3 || true
for text in alone o1 o2; do
  grep -q "SPAN177 $NAME.pt reads " $LOGS/read-$NAME-$text.log && [ -s $DATA/answers/$NAME.$text.jsonl ] \
    || { echo "the reading failed: $LOGS/read-$NAME-$text.log"; exit 1; }
  say "$(grep "SPAN177 $NAME.pt reads " $LOGS/read-$NAME-$text.log | sed 's/.* reads /reads /' | cut -c1-200)"
done

python3 decide205.py --answers $DATA/answers --wide $WIDE --logs $LOGS \
  --probes $OTHER/other-probes-1.jsonl $OTHER/other-probes-2.jsonl --gold-other $OTHER/gold.json --gold $GOLD \
  $TRIAL > $LOGS/decision.txt 2> $LOGS/decision.err \
  || { echo "decide205.py failed: $LOGS/decision.err"; cat $LOGS/decision.txt; exit 1; }
cat $LOGS/decision.txt
if [ "${MX_SMALL:-0}" = 1 ]; then
  say "run205 small done: the first $BYTES bytes of the texts, 30 blocks of one epoch, the dev parts only"
  exit 0
fi
# the run ended well: the states, what was collected of them and the school texts are removed (they are made
# again in minutes); the weights of the reader and its answers stay
gone $DATA/states /stage205/data/states || exit 1
gone $DATA/cache /stage205/data/cache || exit 1
for n in 2 3 4 5; do
  gone $TEXTS/t$n /data/t2 /data/t3 /data/t4 /data/t5 || exit 1
done
say "run205 done"
