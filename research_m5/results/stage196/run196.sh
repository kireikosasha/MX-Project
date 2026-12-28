#!/bin/bash
# Stage 196: the larger library, read when it is asked.  The library is the one of stage 185 (the paragraphs of SQuAD
# and every paragraph of enwik9, 748 thousand pages).  Two searches with no weights -- over the words alone (stage
# 156) and by the words, the pieces of the words and the pairs of words (stage 193) -- find pages for every question
# of the two halves (wide196.py); the cell reads only the pages found and the pages of the questions themselves,
# written as pages of a library with no question under them, and the questions apart (apart8 of stage 181, read
# again: stage 182 has removed its states); the reader of stage 182, as it is, answers from the first 1, 3, ... pages
# found (pair182.py read), and decide196.py reads the rules of README.
#
#   MX_ENWIK8, MX_ENWIK9   the paths of enwik8 and enwik9
#   MX_MEMORY              the memory of the 90 MB of enwik8 (cache-standard of stage 114)
#   MX_SQUAD               the folder with train-v1.1.json and dev-v1.1.json
#   MX_MANY                the pages of a search the cell reads for a question (5 when it is not said)
#   MX_SMALL=1             a trial: the reader answers the dev half only, no rule
E8=${MX_ENWIK8:?the path of enwik8}
E9=${MX_ENWIK9:?the path of enwik9}
MEM=${MX_MEMORY:?the memory of enwik8}
SQUAD=${MX_SQUAD:?the folder of SQuAD}
MANY=${MX_MANY:-5}
cd "$(dirname "$0")" || exit 1
R=..
M5=../..
KEEP=$M5/colab/cells/enwik8__rotate124-foreign-s256-depth2-dm-256-e33.keep
TAKEN=$M5/colab/pointers/taken.jsonl
COUNTS=$R/stage146/data/word-counts.npz
GOLD=$R/stage175/data/gold.json
PAIR=$R/stage182/data/heads/pair.pt
OWN=$R/stage182/data/answers/pair.jsonl
APART8=$R/stage181/data/apart8
PROBES=$R/stage181/data/apart-probes.jsonl
BASE=data   # what the trial and the run both stand on: the pages found, their texts, the states of the cell
BLOGS=logs
case "$MANY" in
  3) READ="1 3";;
  5) READ="1 3 5";;
  10) READ="1 3 5 10";;
  *) echo "MX_MANY: 3, 5 or 10"; exit 1;;
esac
if [ "${MX_SMALL:-0}" = 1 ]; then
  DATA=data-small; LOGS=logs-small; PART="--part dev"; TRIAL="--trial"
else
  DATA=data; LOGS=logs; PART=""; TRIAL=""
fi
for f in "$E8" "$E9" "$MEM/meta.json" "$KEEP" "$TAKEN" "$COUNTS" "$GOLD" "$PAIR" "$OWN" "$APART8" "$PROBES" \
         "$SQUAD/train-v1.1.json" "$SQUAD/dev-v1.1.json" "$R/stage182/data/found.jsonl" \
         "$R/stage194/data/found-seek.jsonl" "$R/stage185/data/found.wide.jsonl"; do
  [ -s "$f" ] || { echo "$f is not there"; exit 1; }
done
mkdir -p $BASE/states $DATA/answers $LOGS $BLOGS || exit 1
say() { echo "$(date -u +%H:%M:%S) $*"; }
free_gb() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }
disk_mb() { df --output=avail -BM . | tail -1 | tr -dc 0-9; }
gone() {  # gone PATH TAIL...: a folder or a file of this stage is removed, when its path ends as one of the tails
  python3 -c 'import os, shutil, sys
path = os.path.abspath(sys.argv[1])
assert "/stage196/" in path and any(path.endswith(tail) for tail in sys.argv[2:]), path
if os.path.isdir(path):
    shutil.rmtree(path)
elif os.path.exists(path):
    os.remove(path)' "$@"
}

# 1. the two searches over the larger library and the texts of the pages they find
if ! { grep -q "WIDE196 done" $BLOGS/wide.log 2>/dev/null && [ -s $BASE/wlib-pages.jsonl ] && [ -s $BASE/wide.json ] \
       && [ -s $BASE/found.words.jsonl ] && [ -s $BASE/found.seek.jsonl ] && [ -s $BASE/each.words.jsonl ] \
       && [ -s $BASE/each.seek.jsonl ]; }; then
  OMP_NUM_THREADS=1 python3 -I wide196.py --train "$SQUAD/train-v1.1.json" --dev "$SQUAD/dev-v1.1.json" \
    --taken $TAKEN --enwik8 "$E8" --enwik9 "$E9" --found $R/stage182/data/found.jsonl \
    --base-seek $R/stage194/data/found-seek.jsonl --wide $R/stage185/data/found.wide.jsonl --many "$MANY" \
    --out $BASE > $BLOGS/wide.log 2>&1
  grep -q "WIDE196 done" $BLOGS/wide.log || { echo "wide196.py failed: $BLOGS/wide.log"; exit 1; }
  grep "^the check\|^wide .*the test half\|^wide .*the dev half\|^WIDE196 done" $BLOGS/wide.log | cut -c1-330 \
    | while read -r line; do say "$line"; done
fi
python3 -c 'import json, sys
assert json.load(open(sys.argv[1]))["many"] == int(sys.argv[2]), "the pages were found for another MX_MANY"' \
  $BASE/wide.json "$MANY" || exit 1
TEXTS=$(python3 -c 'import json, sys
print(max(json.loads(l)["text"] for l in open(sys.argv[1])))' $BASE/wlib-pages.jsonl) || exit 1
APART=$BASE/states/apart
READS="apart"
LIBS=""
for k in $(seq 1 "$TEXTS"); do
  READS="$READS wlib-$k"
  LIBS="$LIBS $BASE/states/wlib-$k"
done
text_of() {  # text_of NAME: the text
  case "$1" in
    apart) echo "$APART8";;
    *) echo "$BASE/wlib8-${1#wlib-}";;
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
  gone $BASE/cache-$name /data/cache-apart /data/cache-wlib-1 /data/cache-wlib-2 /data/cache-wlib-3 \
    /data/cache-wlib-4 /data/cache-wlib-5 /data/cache-wlib-6 /data/cache-wlib-7 /data/cache-wlib-8 || return 1
  say "$name: the cell has read it: $(grep STATES144 $BLOGS/states-$name.log | cut -c1-120)"
}

# 2. the cell reads the questions apart and the pages found
if [ -n "$TODO" ]; then
  # the disk: the memory of one text 2.6 GB, the tables 0.8 GB, the states about 1.1 GB a text
  DISK=${MX_DISK:-$(( 2600 + 800 + 1100 * (TEXTS + 1) + 300 ))}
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
gone $BASE/tables /stage196/data/tables || exit 1
say "the states of the cell on the pages found and on the questions: $(du -sm $BASE/states | cut -f1) MB"

# 3. the reader of stage 182, as it is, answers from the pages each search found
answer() {  # answer LAW
  local out=$DATA/answers/pair.$1.jsonl log=$LOGS/read-pair-$1.log
  grep -q "PAIR182 .* reads " $log 2>/dev/null && [ -s $out ] && return 0
  OMP_NUM_THREADS=4 python3 $R/stage182/pair182.py read --pair $PAIR --lib $LIBS --pages $BASE/wlib-pages.jsonl \
    --found $BASE/found.$1.jsonl --apart $APART --apart-probes $PROBES --counts $COUNTS --device cpu \
    --many $READ $PART --out $out > $log 2>&1
  grep -q "PAIR182 .* reads " $log && [ -s $out ]
}
for law in words seek; do
  answer $law || { echo "the reading failed: $LOGS/read-pair-$law.log"; exit 1; }
  say "$law: $(grep "PAIR182 .* reads " $LOGS/read-pair-$law.log | cut -c1-240)"
done
python3 decide196.py --data $DATA --numbers $BASE/wide.json --pages $BASE/wlib-pages.jsonl --found $BASE \
  --gold $GOLD --own $OWN $TRIAL > $LOGS/decision.txt 2> $LOGS/decision.err \
  || { echo "decide196.py failed: $LOGS/decision.err"; exit 1; }
cat $LOGS/decision.txt
# beside the rules: every page found is read by itself (a row for a question and a page), for the laws that weigh
# the place of a page in the search against what the reader says of it; a failure here does not stop the run
each() {  # each LAW
  local out=$DATA/answers/each.$1.jsonl log=$LOGS/read-each-$1.log
  grep -q "PAIR182 .* reads " $log 2>/dev/null && [ -s $out ] && return 0
  OMP_NUM_THREADS=4 python3 $R/stage182/pair182.py read --pair $PAIR --lib $LIBS --pages $BASE/wlib-pages.jsonl \
    --found $BASE/each.$1.jsonl --apart $APART --apart-probes $PROBES --counts $COUNTS --device cpu \
    --many 1 $PART --out $out > $log 2>&1
  grep -q "PAIR182 .* reads " $log && [ -s $out ]
}
for law in words seek; do
  if each $law; then
    say "$law, every page by itself: $(grep "PAIR182 .* reads " $LOGS/read-each-$law.log | cut -c1-200)"
  else
    say "$law, every page by itself: the reading failed ($LOGS/read-each-$law.log); the run goes on"
  fi
done
if [ "${MX_SMALL:-0}" = 1 ]; then
  say "run196 small done: the reader has not read the questions of the test half"
  exit 0
fi
# the run ended well: the texts and the states are removed (they are made again in about an hour)
for k in $(seq 1 "$TEXTS"); do
  gone $BASE/wlib8-$k /data/wlib8-1 /data/wlib8-2 /data/wlib8-3 /data/wlib8-4 /data/wlib8-5 /data/wlib8-6 \
    /data/wlib8-7 /data/wlib8-8 || exit 1
done
gone $BASE/states /stage196/data/states || exit 1
say "run196 done"
