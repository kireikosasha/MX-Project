#!/bin/bash
# Stage 175: the pointer gives a run of words -- a third reading that ends the answer (span175.py).  The device of
# stage 168 (the cell, first5, shuf5) is not changed.  The third reader is taught on the five school texts where the
# place of a question says nothing (shuf8 of stage 164 and the texts 2..5 of stage 168: all the questions of the
# training set of SQuAD that the schools hold), its epoch is chosen by the dev half of the questions that stand
# alone under their pages (alone8 of stage 162), and it gives its answers to the questions alone and to the
# questions alone under the page a search found (sole8 of stage 168).  Two readers are taught side by side: one
# that goes over the words only, one that also compares every word with the words of the question; decide175.py
# takes the one that is better on the dev half.  The kept states of the cell were removed after stage 172 (the disk),
# so the tables of the library and the states are made again here, as stage 168 made them.  The steps can be
# repeated: what is done is not done again.
#
#   MX_ENWIK8, MX_ENWIK9   the paths of enwik8 and enwik9
#   MX_MEMORY              the memory of the 90 MB of enwik8 (cache-standard of stage 114)
#   MX_SQUAD               the folder with train-v1.1.json and dev-v1.1.json
#   MX_SMALL=1             a trial: the texts, the tables, the states and what the readings give are made as in
#                          the run and stay for it; then 30 blocks and one epoch for each reader, in data-small and
#                          logs-small; the answers are given to the dev half only
E8=${MX_ENWIK8:?the path of enwik8}
E9=${MX_ENWIK9:?the path of enwik9}
MEM=${MX_MEMORY:?the memory of enwik8}
SQUAD=${MX_SQUAD:?the folder with the files of SQuAD}
cd "$(dirname "$0")" || exit 1
R=..
M5=../..
KEEP=$M5/colab/cells/enwik8__rotate124-foreign-s256-depth2-dm-256-e33.keep
FIRST=$M5/colab/pointers/first5.pt
AGAIN=$M5/colab/pointers/shuf5.pt
JUDGE=$M5/colab/pointers/deed.pt
COUNTS=$R/stage146/data/word-counts.npz
ALONE=$R/stage162/data
SOLE=$R/stage168/data/sole
ONE=$R/stage164/data
BASE=data
BLOGS=logs
if [ "${MX_SMALL:-0}" = 1 ]; then
  DATA=data-small; LOGS=logs-small; EPOCHS=1; TRIAL="--blocks 30"; PART="--part dev"
else
  DATA=data; LOGS=logs; EPOCHS=5; TRIAL=""; PART=""
fi
for f in "$E8" "$E9" "$MEM/meta.json" "$KEEP" "$FIRST" "$AGAIN" "$JUDGE" "$COUNTS" "$SQUAD/train-v1.1.json" \
         "$SQUAD/dev-v1.1.json" "$ALONE/alone8" "$ALONE/alone-probes.jsonl" "$SOLE/sole8" "$SOLE/sole-probes.jsonl" \
         "$ONE/shuf8" "$ONE/shuf-probes.jsonl" "$R/stage145/data/school8" "$R/stage145/data/school-probes.jsonl" \
         "$R/stage139/data/probes.jsonl" "$R/stage168/data/ll/shuf5.alone.npy" "$R/stage168/data/ll/shuf5.sole.npy" \
         "$R/stage165/data/gpt165.alone.jsonl" "$R/stage168/data/gpt165.sole.jsonl"; do
  [ -s "$f" ] || { echo "$f is not there"; exit 1; }
done
mkdir -p $BASE/states $BASE/cache $BLOGS $DATA/heads $DATA/answers $LOGS || exit 1
say() { echo "$(date -u +%H:%M:%S) $*"; }
free_gb() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }
disk_mb() { df --output=avail -BM . | tail -1 | tr -dc 0-9; }
gone() {  # gone PATH TAIL...: a folder or a file of this stage is removed, when its path ends as one of the tails
  python3 -c 'import os, shutil, sys
path = os.path.abspath(sys.argv[1])
assert "/stage175/" in path and any(path.endswith(tail) for tail in sys.argv[2:]), path
if os.path.isdir(path):
    shutil.rmtree(path)
elif os.path.exists(path):
    os.remove(path)' "$@"
}
build() {  # build ORDER...: the tables of the library for the texts of $ALSO
  grep -q "library133 done\|library133 stopped" $BLOGS/tables-$1.log 2>/dev/null && return 0
  OMP_NUM_THREADS=1 python3 $R/stage153/tables153.py --also $ALSO -- --enwik8 "$E8" --enwik9 "$E9" \
    --out $BASE/tables --orders "$@" > $BLOGS/tables-$1.log 2>&1
}
tables() {  # all the orders, in data/tables; three builders side by side when the memory lets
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
states() {  # states NAME TEXT: the states of the cell on the pages of TEXT
  local name=$1 text=$2
  [ -e $BASE/states/$name/done ] && return 0
  OMP_NUM_THREADS=4 python3 $R/stage139/prepare139.py --text $text --enwik8 "$E8" --source "$MEM" \
    --pairs-from "$KEEP" --cache $BASE/cache-$name > $BLOGS/prepare-$name.log 2>&1 \
    || { echo "prepare139.py failed: $BLOGS/prepare-$name.log"; return 1; }
  OMP_NUM_THREADS=4 python3 $R/stage144/states144.py --keep "$KEEP" --out $BASE/states/$name --text $text \
    --cache $BASE/cache-$name --foreign $BASE/tables/size-00900 --split test > $BLOGS/states-$name.log 2>&1
  [ -e $BASE/states/$name/done ] || { echo "states144.py failed: $BLOGS/states-$name.log"; return 1; }
  gone $BASE/cache-$name /data/cache-t1 /data/cache-t2 /data/cache-t3 /data/cache-t4 /data/cache-t5 \
    /data/cache-alone /data/cache-sole || return 1
  say "$name: the states of the cell are kept: $(grep STATES144 $BLOGS/states-$name.log | cut -c1-120)"
}
collect() {  # collect NAME PROBES [--judge J]: what the two readings give at the answers of a text
  local name=$1 probes=$2
  shift 2
  grep -q "SPAN175 collect " $BLOGS/collect-$name.log 2>/dev/null && [ -s $BASE/cache/$name.npz ] && return 0
  OMP_NUM_THREADS=1 python3 span175.py collect --first $FIRST --again $AGAIN --counts $COUNTS \
    --states $BASE/states/$name --probes $probes --out $BASE/cache/$name.npz "$@" > $BLOGS/collect-$name.log 2>&1
  grep -q "SPAN175 collect " $BLOGS/collect-$name.log
}
kept_all() {  # what the readings give is kept for every text
  local name
  for name in t1 t2 t3 t4 t5 alone sole; do
    grep -q "SPAN175 collect " $BLOGS/collect-$name.log 2>/dev/null && [ -s $BASE/cache/$name.npz ] || return 1
  done
}

# the answers people gave to the questions of the dev set
grep -q "^gold175: " $BLOGS/gold.log 2>/dev/null && [ -s $BASE/gold.json ] || python3 -I gold175.py \
  --dev "$SQUAD/dev-v1.1.json" --out $BASE/gold.json > $BLOGS/gold.log 2>&1 || { echo "gold175.py failed: $BLOGS/gold.log"; exit 1; }

# the school texts 2..5 (the text 1 is shuf8 of stage 164): made again as stages 151 and 164 made them
texts_there() { for n in 2 3 4 5; do [ -s $BASE/t$n/shuf8 ] && [ -s $BASE/t$n/shuf-probes.jsonl ] || return 1; done; }
if ! kept_all && ! texts_there; then
  grep -q "^more schools: " $BLOGS/text151.log 2>/dev/null || python3 -I $R/stage151/text151.py \
    --train "$SQUAD/train-v1.1.json" --dev "$SQUAD/dev-v1.1.json" --taken $R/stage139/data/probes.jsonl \
    --school $R/stage145/data/school8 --probes $R/stage145/data/school-probes.jsonl --out $BASE/school \
    > $BLOGS/text151.log 2>&1 || { echo "text151.py failed: $BLOGS/text151.log"; exit 1; }
  for n in 2 3 4 5; do
    grep -q "^shuf8: " $BLOGS/text-$n.log 2>/dev/null && [ -s $BASE/t$n/shuf8 ] || python3 -I $R/stage164/text164.py \
      --school $BASE/school/school8-$n --probes $BASE/school/school-probes-$n.jsonl --out $BASE/t$n \
      > $BLOGS/text-$n.log 2>&1 || { echo "text164.py failed: $BLOGS/text-$n.log"; exit 1; }
    # the same text as stage 168 taught the device on: its answers stand where they stood
    cmp -s $BASE/t$n/shuf-probes.jsonl $R/stage168/data/t$n/shuf-probes.jsonl \
      || { echo "the school text $n is not the text of stage 168"; exit 1; }
  done
  gone $BASE/school /stage175/data/school || exit 1
  say "the school texts 2..5 are made again, the same as in stage 168"
fi

# the tables of the library for the seven texts, the states of the cell on their pages, what the readings give
if ! kept_all; then
  [ "$(disk_mb)" -ge "${MX_DISK:-10500}" ] || [ -e $BASE/tables/done ] \
    || { echo "only $(disk_mb) MB of disk for the tables and the states"; exit 1; }
  ALSO="$ONE/shuf8 $BASE/t2/shuf8 $BASE/t3/shuf8 $BASE/t4/shuf8 $BASE/t5/shuf8 $ALONE/alone8 $SOLE/sole8"
  tables || exit 1
  states t1 $ONE/shuf8 || exit 1
  for n in 2 3 4 5; do
    states t$n $BASE/t$n/shuf8 || exit 1
  done
  states alone $ALONE/alone8 || exit 1
  states sole $SOLE/sole8 || exit 1
  gone $BASE/tables /stage175/data/tables || exit 1
  say "the states of the cell on the seven texts are kept: $(du -sm $BASE/states | cut -f1) MB"
  collect t1 $ONE/shuf-probes.jsonl &
  c1=$!
  collect t2 $BASE/t2/shuf-probes.jsonl &
  c2=$!
  collect t3 $BASE/t3/shuf-probes.jsonl &
  c3=$!
  wait $c1 $c2 $c3 || true
  collect t4 $BASE/t4/shuf-probes.jsonl &
  c1=$!
  collect t5 $BASE/t5/shuf-probes.jsonl &
  c2=$!
  collect alone $ALONE/alone-probes.jsonl --judge $JUDGE &
  c3=$!
  wait $c1 $c2 $c3 || true
  collect sole $SOLE/sole-probes.jsonl --judge $JUDGE || true
  kept_all || { echo "what the readings give is not kept: $BLOGS/collect-*.log"; exit 1; }
fi
say "what the two readings give at the answers is kept: $(du -sm $BASE/cache | cut -f1) MB"
for name in t1 t2 t3 t4 t5 alone sole; do
  say "  $(grep "SPAN175 collect " $BLOGS/collect-$name.log | cut -c1-250)"
done

# the third readers: one that goes over the words, one that also looks at the words of the question
SCHOOLS=""
CACHES=""
for name in t1 t2 t3 t4 t5; do
  SCHOOLS="$SCHOOLS $BASE/states/$name"
  CACHES="$CACHES $BASE/cache/$name.npz"
done
teach() {  # teach NAME [--attend N]
  local name=$1
  shift
  grep -q "SPAN175 teach done" $LOGS/teach-$name.log 2>/dev/null && [ -s $DATA/heads/$name.pt ] && return 0
  OMP_NUM_THREADS=2 python3 span175.py teach --counts $COUNTS --school $SCHOOLS --school-cache $CACHES \
    --dev $BASE/states/alone --dev-cache $BASE/cache/alone.npz --gold $BASE/gold.json --epochs $EPOCHS $TRIAL \
    --out $DATA/heads/$name.pt "$@" > $LOGS/teach-$name.log 2>&1
  grep -q "SPAN175 teach done" $LOGS/teach-$name.log && [ -s $DATA/heads/$name.pt ]
}
teach span &
t1=$!
teach look --attend 24 &
t2=$!
wait $t1 $t2 || true
for name in span look; do
  grep -q "SPAN175 teach done" $LOGS/teach-$name.log && [ -s $DATA/heads/$name.pt ] \
    || { echo "the teaching failed: $LOGS/teach-$name.log"; exit 1; }
  say "$name is taught: $(grep "teach done" $LOGS/teach-$name.log | cut -c1-170)"
done

# the answers
answer() {  # answer NAME TEXT
  grep -q "SPAN175 .* reads " $LOGS/read-$1-$2.log 2>/dev/null && [ -s $DATA/answers/$1.$2.jsonl ] && return 0
  OMP_NUM_THREADS=1 python3 span175.py read --span $DATA/heads/$1.pt --counts $COUNTS --states $BASE/states/$2 \
    --cache $BASE/cache/$2.npz --out $DATA/answers/$1.$2.jsonl $PART > $LOGS/read-$1-$2.log 2>&1
  grep -q "SPAN175 .* reads " $LOGS/read-$1-$2.log
}
answer span alone &
r1=$!
answer span sole &
r2=$!
answer look alone &
r3=$!
answer look sole &
r4=$!
wait $r1 $r2 $r3 $r4 || true
for pair in span.alone span.sole look.alone look.sole; do
  [ -s $DATA/answers/$pair.jsonl ] || { echo "the reading failed: $pair"; exit 1; }
done
say "the answers are given"

if [ "${MX_SMALL:-0}" = 1 ]; then
  python3 decide175.py --data $DATA --gold $BASE/gold.json --part dev > $LOGS/decision-dev.txt 2> $LOGS/decision-dev.err \
    || { echo "decide175.py failed: $LOGS/decision-dev.err"; exit 1; }
  cat $LOGS/decision-dev.txt
  say "run175 small done: nothing has read the questions of the test half"
  exit 0
fi
python3 decide175.py --data $DATA --gold $BASE/gold.json > $LOGS/decision.txt 2> $LOGS/decision.err \
  || { echo "decide175.py failed: $LOGS/decision.err"; exit 1; }
cat $LOGS/decision.txt
# the states of the cell are not needed any more: the disk is short (MX_KEEP_STATES=1: they stay, with the school
# texts, for what follows this stage, and who asked for them removes them)
if [ "${MX_KEEP_STATES:-0}" != 1 ]; then
  gone $BASE/states /stage175/data/states || exit 1
  for n in 2 3 4 5; do
    gone $BASE/t$n/shuf8 /data/t2/shuf8 /data/t3/shuf8 /data/t4/shuf8 /data/t5/shuf8 || exit 1
  done
fi
say "run175 done"
