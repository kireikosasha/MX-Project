#!/bin/bash
# Stage 182: a library that is read once.  Every paragraph of SQuAD is written as a page of a library with no
# question under it (lib182.py: lib8-1, lib8-2, ...), and the cell reads the library once.  The questions it has
# read apart, in stage 181 (apart8).  The search of stage 156 finds pages for every question, and a reader of the
# shape of the reader of stage 177 that gets nothing of the two readings is taught over a question and the first
# three pages found for it: the runs of the three pages and "no answer" share one probability (pair182.py).  On the
# dev half an epoch is chosen; then the reader answers the questions of both halves from the first 1, 3, 5, 10
# pages found and from the page of the question alone, and decide182.py reads the rules of README.
#
#   MX_ENWIK8, MX_ENWIK9   the paths of enwik8 and enwik9
#   MX_MEMORY              the memory of the 90 MB of enwik8 (cache-standard of stage 114)
#   MX_SQUAD               the folder with train-v1.1.json and dev-v1.1.json
#   MX_SMALL=1             a trial: one epoch on a fiftieth of the questions, the dev half only, no rule
E8=${MX_ENWIK8:?the path of enwik8}
E9=${MX_ENWIK9:?the path of enwik9}
MEM=${MX_MEMORY:?the memory of enwik8}
SQUAD=${MX_SQUAD:?the folder of SQuAD}
cd "$(dirname "$0")" || exit 1
R=..
M5=../..
KEEP=$M5/colab/cells/enwik8__rotate124-foreign-s256-depth2-dm-256-e33.keep
TAKEN=$M5/colab/pointers/taken.jsonl
COUNTS=$R/stage146/data/word-counts.npz
GOLD=$R/stage175/data/gold.json
APART=$R/stage181/data/states/apart
PROBES=$R/stage181/data/apart-probes.jsonl
BASE=data   # what the trial and the run both stand on: the library and the states of the cell on it
BLOGS=logs
MANY=3
if [ "${MX_SMALL:-0}" = 1 ]; then
  DATA=data-small; LOGS=logs-small; EPOCHS=1; TRIAL="--share 0.02"
else
  DATA=data; LOGS=logs; EPOCHS=4; TRIAL=""
fi
for f in "$E8" "$E9" "$MEM/meta.json" "$KEEP" "$TAKEN" "$COUNTS" "$GOLD" "$PROBES" "$SQUAD/train-v1.1.json" \
         "$SQUAD/dev-v1.1.json"; do
  [ -s "$f" ] || { echo "$f is not there"; exit 1; }
done
[ -e $APART/done ] || { echo "the cell has not read the questions apart: $APART"; exit 1; }
mkdir -p $BASE/states $DATA/heads $DATA/answers/dev $LOGS $BLOGS || exit 1
say() { echo "$(date -u +%H:%M:%S) $*"; }
free_gb() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }
disk_mb() { df --output=avail -BM . | tail -1 | tr -dc 0-9; }
gone() {  # gone PATH TAIL...: a folder or a file of this stage is removed, when its path ends as one of the tails
  python3 -c 'import os, shutil, sys
path = os.path.abspath(sys.argv[1])
assert "/stage182/" in path and any(path.endswith(tail) for tail in sys.argv[2:]), path
if os.path.isdir(path):
    shutil.rmtree(path)
elif os.path.exists(path):
    os.remove(path)' "$@"
}

# the pages of the library and what the search finds for every question
if [ ! -s $BASE/found.jsonl ] || [ ! -s $BASE/lib-pages.jsonl ]; then
  python3 -I lib182.py --train "$SQUAD/train-v1.1.json" --dev "$SQUAD/dev-v1.1.json" --taken $TAKEN --enwik8 "$E8" \
    --questions $PROBES --out $BASE --teach $MANY --find 10 > $BLOGS/lib182.log 2>&1 \
    || { echo "lib182.py failed: $BLOGS/lib182.log"; exit 1; }
  say "$(grep "^the library" $BLOGS/lib182.log | cut -c1-200)"
fi
TEXTS=$(python3 -c 'import json, sys
print(max(json.loads(l)["text"] for l in open(sys.argv[1])))' $BASE/lib-pages.jsonl) || exit 1
LIBS=""
ALSO=""
MISSING=0
for k in $(seq 1 "$TEXTS"); do
  LIBS="$LIBS $BASE/states/lib-$k"
  ALSO="$ALSO $BASE/lib8-$k"
  [ -e $BASE/states/lib-$k/done ] || MISSING=1
done

build() {  # build ORDER...: the tables of the library of the cell for the texts of pages
  grep -q "library133 done\|library133 stopped" $BLOGS/tables-$1.log 2>/dev/null && return 0
  OMP_NUM_THREADS=1 python3 $R/stage153/tables153.py --also $ALSO -- --enwik8 "$E8" --enwik9 "$E9" \
    --out $BASE/tables --orders "$@" > $BLOGS/tables-$1.log 2>&1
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
  say "the tables of the cell: $(cat $BASE/tables/size-00900/bytes.txt) bytes of enwik9 counted, $(du -sm $BASE/tables | cut -f1) MB"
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
  gone $BASE/cache-$name /data/cache-lib-1 /data/cache-lib-2 /data/cache-lib-3 /data/cache-lib-4 /data/cache-lib-5 \
    /data/cache-lib-6 || return 1
  say "$name: the cell has read it: $(grep STATES144 $BLOGS/states-$name.log | cut -c1-120)"
}

# the cell reads the library, once
if [ $MISSING = 1 ]; then
  for k in $(seq 1 "$TEXTS"); do
    if [ ! -s $BASE/lib8-$k ]; then  # the texts were removed after an earlier reading that did not end: made again
      python3 -I lib182.py --train "$SQUAD/train-v1.1.json" --dev "$SQUAD/dev-v1.1.json" --taken $TAKEN \
        --enwik8 "$E8" --questions $PROBES --out $BASE --teach $MANY --find 10 > $BLOGS/lib182-again.log 2>&1 \
        || { echo "lib182.py failed: $BLOGS/lib182-again.log"; exit 1; }
      break
    fi
  done
  [ "$(disk_mb)" -ge "${MX_DISK:-10000}" ] || { echo "only $(disk_mb) MB of disk"; exit 1; }
  T0=$(date +%s)
  tables || exit 1
  T1=$(date +%s)
  for k in $(seq 1 "$TEXTS"); do
    states lib-$k $BASE/lib8-$k || exit 1
  done
  say "the library is read: $TEXTS texts; the tables of the cell took $(( (T1 - T0) / 60 )) minutes, the reading $(( ($(date +%s) - T1) / 60 )) minutes"
fi
gone $BASE/tables /stage182/data/tables || exit 1
for k in $(seq 1 "$TEXTS"); do
  gone $BASE/lib8-$k /data/lib8-1 /data/lib8-2 /data/lib8-3 /data/lib8-4 /data/lib8-5 /data/lib8-6 || exit 1
done
say "the states of the cell on the library: $(du -sm $BASE/states | cut -f1) MB"

common() {  # what teach and read both get
  echo --lib $LIBS --pages $BASE/lib-pages.jsonl --found $BASE/found.jsonl --apart $APART --apart-probes $PROBES \
    --counts $COUNTS --device cpu
}
if ! { grep -q "PAIR182 teach done" $LOGS/teach-pair.log 2>/dev/null && [ -s $DATA/heads/pair.pt ]; }; then
  OMP_NUM_THREADS=4 python3 pair182.py teach $(common) --gold $GOLD --many $MANY --epochs $EPOCHS $TRIAL \
    --out $DATA/heads/pair.pt > $LOGS/teach-pair.log 2>&1
fi
grep -q "PAIR182 teach done" $LOGS/teach-pair.log && [ -s $DATA/heads/pair.pt ] \
  || { echo "the teaching failed: $LOGS/teach-pair.log"; exit 1; }
say "$(grep "PAIR182 teach on" $LOGS/teach-pair.log | sed 's/.*: a reader of/a reader of/' | cut -c1-420)"
say "$(grep "teach done" $LOGS/teach-pair.log | cut -c1-120)"

answer() {  # answer OUT LOG [--part dev]
  local out=$1 log=$2
  shift 2
  grep -q "PAIR182 .* reads " $log 2>/dev/null && [ -s $out ] && return 0
  OMP_NUM_THREADS=4 python3 pair182.py read --pair $DATA/heads/pair.pt $(common) --many 1 3 5 10 --out $out "$@" \
    > $log 2>&1
  grep -q "PAIR182 .* reads " $log && [ -s $out ]
}
decide() {
  python3 decide182.py --answers $DATA/answers --dev $R/stage177/data/answers/dev $R/stage181/data/answers/dev \
    --test $R/stage179/data/answers $R/stage177/data/answers $R/stage181/data/answers $R/stage175/data/answers \
    $R/stage176/data --gold $GOLD --many $MANY "$@"
}
answer $DATA/answers/dev/pair.jsonl $LOGS/read-pair-dev.log --part dev \
  || { echo "the reading failed: $LOGS/read-pair-dev.log"; exit 1; }
say "$(grep "PAIR182 .* reads " $LOGS/read-pair-dev.log | cut -c1-260)"
if [ "${MX_SMALL:-0}" = 1 ]; then
  decide --trial > $LOGS/decision-dev.txt 2> $LOGS/decision-dev.err || { echo "decide182.py failed: $LOGS/decision-dev.err"; exit 1; }
  cat $LOGS/decision-dev.txt
  say "run182 small done: nothing has read the questions of the test half"
  exit 0
fi
answer $DATA/answers/pair.jsonl $LOGS/read-pair.log || { echo "the reading failed: $LOGS/read-pair.log"; exit 1; }
say "$(grep "PAIR182 .* reads " $LOGS/read-pair.log | cut -c1-260)"
decide > $LOGS/decision.txt 2> $LOGS/decision.err || { echo "decide182.py failed: $LOGS/decision.err"; exit 1; }
cat $LOGS/decision.txt
say "run182 done"
