#!/bin/bash
# Stage 180: the device reads the three pages a search found, not one.  On the page found first the device gives
# the answer to 39.6 % of the questions (stage 175); the search puts the page of the question first for 72 % of
# them, second for 9 %, third for 3 %.  Here every question of both halves stands alone under the page found second
# and third (pick8-2, pick8-3 of stage 169), the cell reads those pages, the two readings and the judge are
# collected, and the third reader of stage 175 (look) gives its answer on each page.  decide180.py then takes one
# of the three answers of a question by a chooser fitted on the dev half, and reads the rules of README on the test
# half.  Nothing is taught.  If stage 179 has let the reader with nothing of the two readings (blind) read the test
# half, it reads the two pages too, and its chooser gets nothing of the pointers.
#
#   MX_ENWIK8, MX_ENWIK9   the paths of enwik8 and enwik9
#   MX_MEMORY              the memory of the 90 MB of enwik8 (cache-standard of stage 114)
E8=${MX_ENWIK8:?the path of enwik8}
E9=${MX_ENWIK9:?the path of enwik9}
MEM=${MX_MEMORY:?the memory of enwik8}
cd "$(dirname "$0")" || exit 1
R=..
M5=../..
KEEP=$M5/colab/cells/enwik8__rotate124-foreign-s256-depth2-dm-256-e33.keep
FIRST=$M5/colab/pointers/first5.pt
AGAIN=$M5/colab/pointers/shuf5.pt
JUDGE=$M5/colab/pointers/deed.pt
COUNTS=$R/stage146/data/word-counts.npz
PICK=$R/stage169/data
LOOK=$R/stage175/data/heads/look.pt
BLIND=$R/stage177/data/heads/blind.pt
DATA=data
LOGS=logs
for f in "$E8" "$E9" "$MEM/meta.json" "$KEEP" "$FIRST" "$AGAIN" "$JUDGE" "$COUNTS" "$LOOK" \
         $PICK/pick8-2 $PICK/pick8-3 $PICK/pick-probes-2.jsonl $PICK/pick-probes-3.jsonl \
         $R/stage175/data/gold.json $R/stage175/data/answers/look.sole.jsonl $R/stage176/data/gpt176.sole.jsonl; do
  [ -s "$f" ] || { echo "$f is not there"; exit 1; }
done
grep -q "the reader taken is look" $R/stage175/logs/decision.txt || { echo "the reader of stage 175 is not look"; exit 1; }
# the reader with nothing of the two readings takes part only when stage 179 has let it read the test half
WITHOUT=0
if grep -q "^  M: " $R/stage179/logs/decision.txt 2>/dev/null && [ -s $R/stage179/data/answers/blind.sole.jsonl ] \
   && [ -s $BLIND ]; then
  WITHOUT=1
fi
mkdir -p $DATA/states $DATA/cache $DATA/answers $LOGS || exit 1
say() { echo "$(date -u +%H:%M:%S) $*"; }
free_gb() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }
disk_mb() { df --output=avail -BM . | tail -1 | tr -dc 0-9; }
gone() {  # gone PATH TAIL...: a folder or a file of this stage is removed, when its path ends as one of the tails
  python3 -c 'import os, shutil, sys
path = os.path.abspath(sys.argv[1])
assert "/stage180/" in path and any(path.endswith(tail) for tail in sys.argv[2:]), path
if os.path.isdir(path):
    shutil.rmtree(path)
elif os.path.exists(path):
    os.remove(path)' "$@"
}
build() {  # build ORDER...: the tables of the library for the two texts
  grep -q "library133 done\|library133 stopped" $LOGS/tables-$1.log 2>/dev/null && return 0
  OMP_NUM_THREADS=1 python3 $R/stage153/tables153.py --also $PICK/pick8-2 $PICK/pick8-3 -- --enwik8 "$E8" \
    --enwik9 "$E9" --out $DATA/tables --orders "$@" > $LOGS/tables-$1.log 2>&1
}
tables() {  # all the orders; three builders side by side when the memory lets
  local g k p1 p2 p3
  [ -e $DATA/tables/done ] && return 0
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
    grep -q "library133 done\|library133 stopped" $LOGS/tables-$g.log || { echo "the tables failed: $LOGS/tables-$g.log"; return 1; }
  done
  for k in 8 12 16 24 32; do
    [ -s $DATA/tables/size-00900/order-$k.pair.npy ] || { echo "no table of order $k in $DATA/tables"; return 1; }
  done
  touch $DATA/tables/done
  say "the tables of the library: $(cat $DATA/tables/size-00900/bytes.txt) bytes of enwik9 counted, $(du -sm $DATA/tables | cut -f1) MB"
}
states() {  # states NAME TEXT: the states of the cell on the pages of TEXT
  local name=$1 text=$2
  [ -e $DATA/states/$name/done ] && return 0
  OMP_NUM_THREADS=4 python3 $R/stage139/prepare139.py --text $text --enwik8 "$E8" --source "$MEM" \
    --pairs-from "$KEEP" --cache $DATA/cache-$name > $LOGS/prepare-$name.log 2>&1 \
    || { echo "prepare139.py failed: $LOGS/prepare-$name.log"; return 1; }
  OMP_NUM_THREADS=4 python3 $R/stage144/states144.py --keep "$KEEP" --out $DATA/states/$name --text $text \
    --cache $DATA/cache-$name --foreign $DATA/tables/size-00900 --split test > $LOGS/states-$name.log 2>&1
  [ -e $DATA/states/$name/done ] || { echo "states144.py failed: $LOGS/states-$name.log"; return 1; }
  gone $DATA/cache-$name /data/cache-pick2 /data/cache-pick3 || return 1
  say "$name: the states of the cell are kept: $(grep STATES144 $LOGS/states-$name.log | cut -c1-120)"
}
collect() {  # collect NAME PROBES: what the two readings and the judge give at the answers of a text
  grep -q "SPAN175 collect " $LOGS/collect-$1.log 2>/dev/null && [ -s $DATA/cache/$1.npz ] && return 0
  OMP_NUM_THREADS=2 python3 $R/stage175/span175.py collect --first $FIRST --again $AGAIN --judge $JUDGE \
    --counts $COUNTS --states $DATA/states/$1 --probes $2 --out $DATA/cache/$1.npz > $LOGS/collect-$1.log 2>&1
  grep -q "SPAN175 collect " $LOGS/collect-$1.log && [ -s $DATA/cache/$1.npz ]
}
answer() {  # answer READER HEAD TEXT: both halves of the questions of a text
  local out=$DATA/answers/$1.$3.jsonl log=$LOGS/read-$1-$3.log
  grep -q "SPAN177 .* reads " $log 2>/dev/null && [ -s $out ] && return 0
  OMP_NUM_THREADS=2 python3 $R/stage177/span177.py read --span $2 --counts $COUNTS --states $DATA/states/$3 \
    --cache $DATA/cache/$3.npz --device cpu --out $out > $log 2>&1
  grep -q "SPAN177 .* reads " $log && [ -s $out ]
}
read_all() {  # every answer the decision needs is given
  local name
  for name in look.pick2 look.pick3; do [ -s $DATA/answers/$name.jsonl ] || return 1; done
  if [ $WITHOUT = 1 ]; then
    for name in blind.pick2 blind.pick3; do [ -s $DATA/answers/$name.jsonl ] || return 1; done
  fi
}

if ! read_all; then
  # the tables of the library for the two texts, the states of the cell on their pages
  if ! { [ -e $DATA/states/pick2/done ] && [ -e $DATA/states/pick3/done ]; }; then
    [ "$(disk_mb)" -ge "${MX_DISK:-6000}" ] || { echo "only $(disk_mb) MB of disk"; exit 1; }
    tables || exit 1
    states pick2 $PICK/pick8-2 || exit 1
    states pick3 $PICK/pick8-3 || exit 1
    gone $DATA/tables /stage180/data/tables || exit 1
  fi
  say "the states of the cell on the two texts are kept: $(du -sm $DATA/states | cut -f1) MB"
  collect pick2 $PICK/pick-probes-2.jsonl &
  c1=$!
  collect pick3 $PICK/pick-probes-3.jsonl
  c2=$?
  wait $c1 || c2=1
  [ $c2 = 0 ] || { echo "the collecting failed: $LOGS/collect-pick2.log, $LOGS/collect-pick3.log"; exit 1; }
  for name in pick2 pick3; do
    say "$(grep "SPAN175 collect " $LOGS/collect-$name.log | cut -c1-200)"
  done
  answer look $LOOK pick2 &
  r1=$!
  answer look $LOOK pick3
  r2=$?
  wait $r1 || r2=1
  [ $r2 = 0 ] || { echo "the reading failed: $LOGS/read-look-pick2.log, $LOGS/read-look-pick3.log"; exit 1; }
  if [ $WITHOUT = 1 ]; then
    answer blind $BLIND pick2 &
    r1=$!
    answer blind $BLIND pick3
    r2=$?
    wait $r1 || r2=1
    [ $r2 = 0 ] || { echo "the reading failed: $LOGS/read-blind-pick2.log, $LOGS/read-blind-pick3.log"; exit 1; }
  fi
  for f in $LOGS/read-*-pick?.log; do
    say "$(grep "SPAN177 .* reads " $f | cut -c1-200)"
  done
fi
read_all || { echo "not every answer is given"; exit 1; }

ALSO=""
[ $WITHOUT = 1 ] && ALSO="--blind $R/stage179/data/answers/blind.sole.jsonl $DATA/answers/blind.pick2.jsonl $DATA/answers/blind.pick3.jsonl"
python3 decide180.py --look $R/stage175/data/answers/look.sole.jsonl $DATA/answers/look.pick2.jsonl \
  $DATA/answers/look.pick3.jsonl $ALSO --probes $PICK/pick-probes-2.jsonl $PICK/pick-probes-3.jsonl \
  --reference $R/stage176/data/gpt176.sole.jsonl --gold $R/stage175/data/gold.json \
  > $LOGS/decision.txt 2> $LOGS/decision.err || { echo "decide180.py failed: $LOGS/decision.err"; exit 1; }
cat $LOGS/decision.txt
# the states of the cell on the two texts (3 GB) go; what the readings gave and the answers stay
gone $DATA/states /stage180/data/states || exit 1
say "run180 done"
