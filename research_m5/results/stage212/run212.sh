#!/bin/bash
# Stage 212: the ladder of the dictionary.  Stage 208: the reader of the device needs no net that reads -- over the
# vector of a word counted from the library, its look, its letters and the signs before it, it answers as often as
# over the states of the cell.  Here the same reader is taught the same way (run208.sh, step by step) over the same
# states with the vector of a word taken from another dictionary:
#   w090    counted the same way from the first 90 MB of the library (stage 201: counted-00090.npz)
#   glove   not counted here: GloVe of 100 numbers, made by other people of 6 billion words (trial154)
# next to the two readers of stage 208: letters (no dictionary) and words (the dictionary of 900 MB).  enc208.py
# makes the states; a reader of the shape of blind is taught over them as blind was and answers the questions of
# SQuAD alone under their pages and the questions of the five other sets of stage 188.  decide212.py reads the
# rules of README: does the dictionary grow with the library it is counted from.
#
#   MX_SQUAD     the folder with train-v1.1.json and dev-v1.1.json (the school texts 2..5 are made again)
#   MX_KINDS     the kinds, in the order they are run (default: w090 glove)
#   MX_DISK      MB of disk the states of one kind need (default 7200; 1100 more when nothing is collected yet)
#   MX_SMALL=1   a trial on the first 400000 bytes of the texts: one school text, 30 blocks of one epoch, the dev
#                parts only, all in data-small and logs-small; no rule is read (MX_BYTES, MX_BLOCKS: a trial on
#                less, to check the program)
SQUAD=${MX_SQUAD:?the folder with the files of SQuAD}
KINDS=${MX_KINDS:-w090 glove}
cd "$(dirname "$0")" || exit 1
R=..
COUNTS=$R/stage146/data/word-counts.npz
GOLD=$R/stage175/data/gold.json
OTHER=$R/stage188/data
WIDE=$R/stage199/data/answers    # blind.alone.jsonl, blind.o1.jsonl, blind.o2.jsonl: the device over the cell
SMALL=$R/stage205/data/answers   # tiny.alone.jsonl, tiny.o1.jsonl, tiny.o2.jsonl: BERT-tiny frozen
FLOOR=$R/stage208/data/answers   # words.*.jsonl, letters.*.jsonl: the two readers of stage 208
vectors_of() {  # vectors_of KIND: the dictionary of a kind
  case "$1" in
    w090) echo "$R/stage201/data/vectors/counted-00090.npz";;
    glove) echo "$R/trial154/data/glove100.npz";;
  esac
}
TEXTS=data   # the school texts 2..5, made again
if [ "${MX_SMALL:-0}" = 1 ]; then
  DATA=data-small; LOGS=logs-small; EPOCHS=1; BLOCKS="--blocks ${MX_BLOCKS:-30}"; PART="--part dev"; TRIAL="--trial"
  BYTES=${MX_BYTES:-400000}; SCHOOL="t1"
else
  DATA=data; LOGS=logs; EPOCHS=5; BLOCKS=""; PART=""; TRIAL=""; BYTES=0; SCHOOL="t1 t2 t3 t4 t5"
fi
for f in "$COUNTS" "$GOLD" "$R/stage208/enc208.py" "$SQUAD/train-v1.1.json" "$SQUAD/dev-v1.1.json" \
         "$R/stage164/data/shuf8" "$R/stage164/data/shuf-probes.jsonl" "$R/stage162/data/alone8" \
         "$R/stage162/data/alone-probes.jsonl" "$OTHER/other8-1" "$OTHER/other8-2" "$OTHER/other-probes-1.jsonl" \
         "$OTHER/other-probes-2.jsonl" "$OTHER/gold.json" "$WIDE/blind.alone.jsonl" "$WIDE/blind.o1.jsonl" \
         "$WIDE/blind.o2.jsonl" "$R/stage145/data/school8" "$R/stage145/data/school-probes.jsonl" \
         "$R/stage139/data/probes.jsonl" "$R/stage186/logs/check-agree.log" "$FLOOR/words.alone.jsonl" \
         "$FLOOR/words.o1.jsonl" "$FLOOR/words.o2.jsonl" "$FLOOR/letters.alone.jsonl" "$FLOOR/letters.o1.jsonl" \
         "$FLOOR/letters.o2.jsonl"; do
  [ -s "$f" ] || { echo "$f is not there"; exit 1; }
done
grep -q "FREE186 agree: the same answer at" $R/stage186/logs/check-agree.log \
  || { echo "the check of the collect without pointers (stage 186) has not passed"; exit 1; }
for n in 2 3 4 5; do
  [ -s $R/stage168/data/t$n/shuf-probes.jsonl ] || { echo "the probes of the school text $n are not there"; exit 1; }
done
for kind in $KINDS; do
  [ -n "$(vectors_of $kind)" ] || { echo "a kind is w090 or glove, not $kind"; exit 1; }
  [ -s "$(vectors_of $kind)" ] || { echo "$(vectors_of $kind) is not there"; exit 1; }
done
mkdir -p $TEXTS $DATA/states $DATA/cache $DATA/heads $DATA/answers $DATA/probes $LOGS || exit 1
say() { echo "$(date -u +%H:%M:%S) $*"; }
disk_mb() { df --output=avail -BM . | tail -1 | tr -dc 0-9; }
gone() {  # gone PATH TAIL...: a folder or a file of this stage is removed, when its path ends as one of the tails
  python3 -c 'import os, shutil, sys
path = os.path.abspath(sys.argv[1])
assert "/stage212/" in path and any(path.endswith(tail) for tail in sys.argv[2:]), path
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
taught() { grep -q "SPAN177 teach done" $LOGS/teach-$1.log 2>/dev/null && [ -s $DATA/heads/$1.pt ]; }
answered() {  # answered KIND: its three files of answers are there
  for text in alone o1 o2; do
    grep -q "SPAN177 $1.pt reads " $LOGS/read-$1-$text.log 2>/dev/null && [ -s $DATA/answers/$1.$text.jsonl ] || return 1
  done
}
all_taught() { for kind in $KINDS; do taught $kind || return 1; done; }

# 1. the school texts 2..5, made again as stage 175 made them (the same as in stage 168); the run only
if [ $BYTES = 0 ] && ! all_taught; then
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
    gone $TEXTS/school /stage212/data/school || exit 1
    say "the school texts 2..5 are made again, the same as in stage 168"
  fi
fi

# 2. what is said of the words of a text with no net, with the dictionary of the kind; what a reader takes of the
#    text is kept with no pointer (it does not depend on the states: it is kept once for all the kinds)
states() {  # states KIND NAME
  local kind=$1 name=$2
  [ -e $DATA/states/$kind/$name/done ] && return 0
  MX_RESULTS=$R OMP_NUM_THREADS=4 python3 $R/stage208/enc208.py states --kind words \
    --vectors "$(vectors_of $kind)" --text "$(text_of $name)" \
    --out $DATA/states/$kind/$name --bytes $BYTES > $LOGS/states-$kind-$name.log 2>&1
  [ -e $DATA/states/$kind/$name/done ] || { echo "enc208.py failed: $LOGS/states-$kind-$name.log"; return 1; }
  say "$kind, $name: $(grep "ENC208 " $LOGS/states-$kind-$name.log | sed 's/.*ENC208 //' | cut -c1-260)"
}
collect() {  # collect KIND NAME
  local kind=$1 name=$2
  grep -q "FREE186 collect " $LOGS/collect-$name.log 2>/dev/null && [ -s $DATA/cache/$name.npz ] && return 0
  if [ $BYTES != 0 ]; then
    python3 -c 'import json, sys
limit = int(sys.argv[3]) - 2000
with open(sys.argv[1]) as fh, open(sys.argv[2], "w") as out:
    out.writelines(line for line in fh if (lambda p: p["at"] + p["length"] < limit)(json.loads(line)))' \
      "$(all_probes_of $name)" $DATA/probes/$name.jsonl $BYTES || return 1
  fi
  OMP_NUM_THREADS=1 python3 $R/stage186/free186.py collect --prefix --relative --counts $COUNTS \
    --states $DATA/states/$kind/$name --probes "$(probes_of $name)" --out $DATA/cache/$name.npz \
    > $LOGS/collect-$name.log 2>&1
  grep -q "FREE186 collect " $LOGS/collect-$name.log && [ -s $DATA/cache/$name.npz ] \
    || { echo "free186.py collect failed: $LOGS/collect-$name.log"; return 1; }
  say "$name: $(grep "FREE186 collect " $LOGS/collect-$name.log | sed 's/.*FREE186 collect //' | cut -c1-150)"
}
answer() {  # answer KIND TEXT
  grep -q "SPAN177 $1.pt reads " $LOGS/read-$1-$2.log 2>/dev/null && [ -s $DATA/answers/$1.$2.jsonl ] && return 0
  OMP_NUM_THREADS=1 python3 $R/stage177/span177.py read --span $DATA/heads/$1.pt --counts $COUNTS \
    --states $DATA/states/$1/$2 --cache $DATA/cache/$2.npz --device cpu --out $DATA/answers/$1.$2.jsonl \
    $PART > $LOGS/read-$1-$2.log 2>&1
  grep -q "SPAN177 $1.pt reads " $LOGS/read-$1-$2.log && [ -s $DATA/answers/$1.$2.jsonl ]
}

for kind in $KINDS; do
  if answered $kind; then
    say "$kind: its answers are there"
    continue
  fi
  # 3. a reader of the shape of blind over what is said of the words, taught as blind was
  if ! taught $kind; then
    need=${MX_DISK:-7200}
    [ -s $DATA/cache/t5.npz ] || need=$((need + 1100))  # what is collected of the texts is kept once for the kinds
    [ $BYTES != 0 ] || [ "$(disk_mb)" -ge $need ] || [ -e $DATA/states/$kind/t5/done ] \
      || { echo "only $(disk_mb) MB of disk for the states of $kind, $need are needed"; exit 1; }
    t0=$(date +%s)
    for name in $SCHOOL alone; do
      states $kind $name || exit 1
    done
    say "$kind: the school and the questions alone are kept: $(( $(date +%s) - t0 )) seconds," \
      "$(du -sm $DATA/states/$kind | cut -f1) MB of states"
    for name in $SCHOOL alone; do
      collect $kind $name || exit 1
    done
    schools=""; caches=""
    for name in $SCHOOL; do
      schools="$schools $DATA/states/$kind/$name"
      caches="$caches $DATA/cache/$name.npz"
    done
    OMP_NUM_THREADS=4 python3 $R/stage177/span177.py teach --counts $COUNTS --school $schools --school-cache $caches \
      --dev $DATA/states/$kind/alone --dev-cache $DATA/cache/alone.npz --gold $GOLD --epochs $EPOCHS $BLOCKS \
      --device cpu --out $DATA/heads/$kind.pt --attend 24 --blind > $LOGS/teach-$kind.log 2>&1
    taught $kind || { echo "the teaching failed: $LOGS/teach-$kind.log"; exit 1; }
  fi
  say "$kind: $(grep "SPAN177 teach on" $LOGS/teach-$kind.log | sed 's/.*: a third reader/a third reader/' | cut -c1-200)"
  grep "^epoch " $LOGS/teach-$kind.log | cut -c1-200 | while read -r line; do say "$kind: $line"; done
  say "$kind: $(grep "teach done" $LOGS/teach-$kind.log | sed 's/.*SPAN177 //' | cut -c1-150)"

  # 4. the school is over: its states go; the questions of the five other sets
  if [ $BYTES = 0 ]; then
    for name in $SCHOOL; do
      gone $DATA/states/$kind/$name /$kind/t1 /$kind/t2 /$kind/t3 /$kind/t4 /$kind/t5 || exit 1
    done
  fi
  for name in alone o1 o2; do
    states $kind $name || exit 1
    collect $kind $name || exit 1
  done

  # 5. the answers
  answer $kind alone &
  a1=$!
  answer $kind o1 &
  a2=$!
  answer $kind o2 &
  a3=$!
  wait $a1 $a2 $a3 || true
  for text in alone o1 o2; do
    grep -q "SPAN177 $kind.pt reads " $LOGS/read-$kind-$text.log && [ -s $DATA/answers/$kind.$text.jsonl ] \
      || { echo "the reading failed: $LOGS/read-$kind-$text.log"; exit 1; }
    say "$kind: $(grep "SPAN177 $kind.pt reads " $LOGS/read-$kind-$text.log | sed 's/.* reads /reads /' | cut -c1-200)"
  done
  # the states of the kind go: the next kind needs the disk
  gone $DATA/states/$kind /states/w090 /states/glove || exit 1
done

MX_RESULTS=$R python3 decide212.py --answers $DATA/answers --floor $FLOOR --wide $WIDE --small $SMALL \
  --logs $LOGS --floor-logs $R/stage208/logs \
  --alone-probes $R/stage162/data/alone-probes.jsonl \
  --probes $OTHER/other-probes-1.jsonl $OTHER/other-probes-2.jsonl --gold $GOLD --gold-other $OTHER/gold.json \
  --kinds $KINDS $TRIAL > $LOGS/decision.txt 2> $LOGS/decision.err \
  || { echo "decide212.py failed: $LOGS/decision.err"; cat $LOGS/decision.txt; exit 1; }
cat $LOGS/decision.txt
if [ "${MX_SMALL:-0}" = 1 ]; then
  say "run212 small done: the first $BYTES bytes of the texts, ${MX_BLOCKS:-30} blocks of one epoch," \
    "the dev parts only"
  exit 0
fi
# the run ended well: what was collected and the school texts are removed (they are made again in minutes); the
# weights of the readers and their answers stay
gone $DATA/states /stage212/data/states || exit 1
gone $DATA/cache /stage212/data/cache || exit 1
for n in 2 3 4 5; do
  gone $TEXTS/t$n /data/t2 /data/t3 /data/t4 /data/t5 || exit 1
done
say "run212 done"
