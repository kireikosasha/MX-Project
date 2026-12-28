#!/bin/bash
# Stage 198: a school on the pages of the larger library.  The reader of stage 182 was taught on pages a search found
# among the paragraphs of the training set of SQuAD; among the 748 thousand pages of the larger library (stage 196)
# it loses on the choice of a page.  Here questions of the schools get the pages the new search finds for them among
# all the pages (school198.py); the cell reads the pages found for them and for the two halves of the test, and the
# questions apart (apart8 of stage 181); the reader as it is goes to school again on these pages, with three pages
# a question and with five (tune198.py), and answers the two halves (pair182.py read); decide198.py reads the rules
# of README.
#
#   MX_ENWIK8, MX_ENWIK9   the paths of enwik8 and enwik9
#   MX_MEMORY              the memory of the 90 MB of enwik8 (cache-standard of stage 114)
#   MX_SQUAD               the folder with train-v1.1.json and dev-v1.1.json
#   MX_SCHOOL              how many questions of the schools are drawn (3000 when it is not said)
#   MX_SMALL=1             a trial: a twentieth of the school, one epoch, the dev half only, no rule
E8=${MX_ENWIK8:?the path of enwik8}
E9=${MX_ENWIK9:?the path of enwik9}
MEM=${MX_MEMORY:?the memory of enwik8}
SQUAD=${MX_SQUAD:?the folder of SQuAD}
SCHOOL=${MX_SCHOOL:-3000}
MANY=5
cd "$(dirname "$0")" || exit 1
R=..
M5=../..
KEEP=$M5/colab/cells/enwik8__rotate124-foreign-s256-depth2-dm-256-e33.keep
TAKEN=$M5/colab/pointers/taken.jsonl
COUNTS=$R/stage146/data/word-counts.npz
GOLD=$R/stage175/data/gold.json
PAIR=$R/stage182/data/heads/pair.pt
APART8=$R/stage181/data/apart8
PROBES=$R/stage181/data/apart-probes.jsonl
SEEK=$R/stage196/data/found.seek.jsonl
WAS=$R/stage196/data/answers/pair.seek.jsonl
BASE=data   # what the trial and the run both stand on: the pages found, their texts, the states of the cell
BLOGS=logs
if [ "${MX_SMALL:-0}" = 1 ]; then
  DATA=data-small; LOGS=logs-small; PART="--part dev"; TRIAL="--trial"; SHARE="--share 0.05 --epochs 1"
else
  DATA=data; LOGS=logs; PART=""; TRIAL=""; SHARE=""
fi
for f in "$E8" "$E9" "$MEM/meta.json" "$KEEP" "$TAKEN" "$COUNTS" "$GOLD" "$PAIR" "$APART8" "$PROBES" "$SEEK" "$WAS" \
         "$SQUAD/train-v1.1.json" "$SQUAD/dev-v1.1.json" "$R/stage182/data/found.jsonl"; do
  [ -s "$f" ] || { echo "$f is not there"; exit 1; }
done
mkdir -p $BASE/states $DATA/answers $DATA/heads $LOGS $BLOGS || exit 1
say() { echo "$(date -u +%H:%M:%S) $*"; }
free_gb() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }
disk_mb() { df --output=avail -BM . | tail -1 | tr -dc 0-9; }
gone() {  # gone PATH TAIL...: a folder or a file of this stage is removed, when its path ends as one of the tails
  python3 -c 'import os, shutil, sys
path = os.path.abspath(sys.argv[1])
assert "/stage198/" in path and any(path.endswith(tail) for tail in sys.argv[2:]), path
if os.path.isdir(path):
    shutil.rmtree(path)
elif os.path.exists(path):
    os.remove(path)' "$@"
}

# 1. the new search over the larger library for questions of the schools, and the texts of the pages to read
if ! { grep -q "SCHOOL198 done" $BLOGS/school.log 2>/dev/null && [ -s $BASE/slib-pages.jsonl ] \
       && [ -s $BASE/school.json ] && [ -s $BASE/found.jsonl ]; }; then
  OMP_NUM_THREADS=1 python3 -I school198.py --train "$SQUAD/train-v1.1.json" --dev "$SQUAD/dev-v1.1.json" \
    --taken $TAKEN --enwik8 "$E8" --enwik9 "$E9" --found $R/stage182/data/found.jsonl --seek $SEEK \
    --school "$SCHOOL" --many $MANY --out $BASE > $BLOGS/school.log 2>&1
  grep -q "SCHOOL198 done" $BLOGS/school.log || { echo "school198.py failed: $BLOGS/school.log"; exit 1; }
  grep "^the check\|^the school\|^SCHOOL198 done" $BLOGS/school.log | cut -c1-420 \
    | while read -r line; do say "$line"; done
fi
TEXTS=$(python3 -c 'import json, sys
print(max(json.loads(l)["text"] for l in open(sys.argv[1])))' $BASE/slib-pages.jsonl) || exit 1
APART=$BASE/states/apart
READS="apart"
LIBS=""
for k in $(seq 1 "$TEXTS"); do
  READS="$READS slib-$k"
  LIBS="$LIBS $BASE/states/slib-$k"
done
text_of() {  # text_of NAME: the text
  case "$1" in
    apart) echo "$APART8";;
    *) echo "$BASE/slib8-${1#slib-}";;
  esac
}
TODO=""
ALSO=""
for name in $READS; do
  [ -e $BASE/states/$name/done ] && continue
  [ -s "$(text_of $name)" ] || { echo "$(text_of $name) is not there (a run that ended well removed it)"; exit 1; }
  TODO="$TODO $name"
  ALSO="$ALSO $(text_of $name)"
done

build() {  # build ORDER...: the tables of the library of the cell for the texts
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
    grep -q "library133 done\|library133 stopped" $BLOGS/tables-$g.log \
      || { echo "the tables failed: $BLOGS/tables-$g.log"; return 1; }
  done
  for k in 8 12 16 24 32; do
    [ -s $BASE/tables/size-00900/order-$k.pair.npy ] || { echo "no table of order $k in $BASE/tables"; return 1; }
  done
  touch $BASE/tables/done
  say "the tables of the cell: $(cat $BASE/tables/size-00900/bytes.txt) bytes of enwik9 counted," \
    "$(du -sm $BASE/tables | cut -f1) MB"
}
states() {  # states NAME: the states of the cell on a text
  local name=$1 text
  text=$(text_of $name)
  [ -e $BASE/states/$name/done ] && return 0
  OMP_NUM_THREADS=4 python3 $R/stage139/prepare139.py --text $text --enwik8 "$E8" --source "$MEM" \
    --pairs-from "$KEEP" --cache $BASE/cache-$name > $BLOGS/prepare-$name.log 2>&1 \
    || { echo "prepare139.py failed: $BLOGS/prepare-$name.log"; return 1; }
  OMP_NUM_THREADS=4 python3 $R/stage144/states144.py --keep "$KEEP" --out $BASE/states/$name --text $text \
    --cache $BASE/cache-$name --foreign $BASE/tables/size-00900 --split test > $BLOGS/states-$name.log 2>&1
  [ -e $BASE/states/$name/done ] || { echo "states144.py failed: $BLOGS/states-$name.log"; return 1; }
  gone $BASE/cache-$name /data/cache-apart /data/cache-slib-1 /data/cache-slib-2 /data/cache-slib-3 \
    /data/cache-slib-4 /data/cache-slib-5 /data/cache-slib-6 /data/cache-slib-7 /data/cache-slib-8 || return 1
  say "$name: the cell has read it: $(grep STATES144 $BLOGS/states-$name.log | cut -c1-120)"
}

# 2. the cell reads the questions apart and the pages found
if [ -n "$TODO" ]; then
  # the disk: the memory of one text 2.6 GB, the tables 1.7 GB, the states about 1.1 GB a text
  DISK=${MX_DISK:-$(( 2600 + 1700 + 1100 * (TEXTS + 1) + 300 ))}
  [ "$(disk_mb)" -ge "$DISK" ] || { echo "only $(disk_mb) MB of disk, the run asks for $DISK"; exit 1; }
  T0=$(date +%s)
  tables || exit 1
  T1=$(date +%s)
  for name in $TODO; do
    states $name || exit 1
  done
  say "the pages are read: $TEXTS texts and the questions; the tables of the cell took $(( (T1 - T0) / 60 ))" \
    "minutes, the reading $(( ($(date +%s) - T1) / 60 )) minutes"
fi
gone $BASE/tables /stage198/data/tables || exit 1
say "the states of the cell on the pages found and on the questions: $(du -sm $BASE/states | cut -f1) MB"

common() {  # what the school and the reading both get
  echo --lib $LIBS --pages $BASE/slib-pages.jsonl --found $BASE/found.jsonl --apart $APART --apart-probes $PROBES \
    --counts $COUNTS --device cpu
}
# 3. the reader of stage 182 goes to school again: with three pages a question, with five
tune() {  # tune NAME MANY
  local out=$DATA/heads/$1.pt log=$LOGS/tune-$1.log
  grep -q "TUNE198 done" $log 2>/dev/null && [ -s $out ] && return 0
  OMP_NUM_THREADS=4 python3 tune198.py --pair $PAIR $(common) --gold $GOLD --many $2 $SHARE --out $out > $log 2>&1
  grep -q "TUNE198 done" $log && [ -s $out ]
}
for many in 3 5; do
  tune tune$many $many || { echo "the school failed: $LOGS/tune-tune$many.log"; exit 1; }
  say "tune$many: $(grep "TUNE198 on" $LOGS/tune-tune$many.log | sed 's/.*: the reader/the reader/' | cut -c1-420)"
  grep "^epoch " $LOGS/tune-tune$many.log | cut -c1-200 | while read -r line; do say "tune$many: $line"; done
  say "tune$many: $(grep "TUNE198 done" $LOGS/tune-tune$many.log | cut -c1-140)"
done

# 4. the reader as it is and the two taught further answer from the pages found
answer() {  # answer NAME PAIR
  local out=$DATA/answers/$1.jsonl log=$LOGS/read-$1.log
  grep -q "PAIR182 .* reads " $log 2>/dev/null && [ -s $out ] && return 0
  OMP_NUM_THREADS=4 python3 $R/stage182/pair182.py read --pair $2 $(common) --many 1 3 5 $PART --out $out \
    > $log 2>&1
  grep -q "PAIR182 .* reads " $log && [ -s $out ]
}
for name in start tune3 tune5; do
  case $name in
    start) head=$PAIR;;
    *) head=$DATA/heads/$name.pt;;
  esac
  answer $name $head || { echo "the reading failed: $LOGS/read-$name.log"; exit 1; }
  say "$name: $(grep "PAIR182 .* reads " $LOGS/read-$name.log | cut -c1-240)"
done
python3 decide198.py --data $DATA --logs $LOGS --numbers $BASE/school.json --pages $BASE/slib-pages.jsonl \
  --found $BASE/found.jsonl --gold $GOLD --was $WAS $TRIAL > $LOGS/decision.txt 2> $LOGS/decision.err \
  || { echo "decide198.py failed: $LOGS/decision.err"; exit 1; }
cat $LOGS/decision.txt
if [ "${MX_SMALL:-0}" = 1 ]; then
  say "run198 small done: the reader has not read the questions of the test half"
  exit 0
fi
# the run ended well: the texts and the states are removed (they are made again in about an hour)
for k in $(seq 1 "$TEXTS"); do
  gone $BASE/slib8-$k /data/slib8-1 /data/slib8-2 /data/slib8-3 /data/slib8-4 /data/slib8-5 /data/slib8-6 \
    /data/slib8-7 /data/slib8-8 || exit 1
done
gone $BASE/states /stage198/data/states || exit 1
say "run198 done"
