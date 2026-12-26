#!/bin/bash
# Stage 169: the loop of the search with a judge kept apart, where the place of a question says nothing.  Stage 158
# saw after its run (no rule) that a second reader taught to know a page without the answer (found) can judge for a
# device that reads: with its weight of "none of them" the device took the second page of the search almost as an
# oracle would, and kept silent on pages without the answer.  That was the layout of the school, with two pages.
# Here every real question stands alone under the paragraph a search found first (sole8 of stage 168), second and
# third (pick8-2, pick8-3: text169.py), and the rules are named before.  Nothing is taught: the ready device
# (whole-6, five) reads -- and the device of stage 168 (first5, shuf5), when it is kept -- and found of stage 158
# judges.  The steps can be repeated: what is done is not done again.
#
#   MX_ENWIK8, MX_ENWIK9   the paths of enwik8 and enwik9
#   MX_MEMORY              the memory of the 90 MB of enwik8 (cache-standard of stage 114)
#   MX_SQUAD               the folder with train-v1.1.json and dev-v1.1.json
#   MX_ONLY=states         stop when the states of the cell on the two texts are kept
E8=${MX_ENWIK8:?the path of enwik8}
E9=${MX_ENWIK9:?the path of enwik9}
MEM=${MX_MEMORY:?the memory of enwik8}
SQUAD=${MX_SQUAD:?the folder with train-v1.1.json and dev-v1.1.json}
cd "$(dirname "$0")" || exit 1
R=..
M5=../..
KEEP=$M5/colab/cells/enwik8__rotate124-foreign-s256-depth2-dm-256-e33.keep
READY1=$M5/colab/pointers/whole-6.pt
READY2=$M5/colab/pointers/five.pt
JUDGE=$R/stage158/data/heads/found.pt
COUNTS=$R/stage146/data/word-counts.npz
SOLE=$R/stage168/data
DATA=data
LOGS=logs
for f in "$E8" "$E9" "$MEM/meta.json" "$SQUAD/train-v1.1.json" "$SQUAD/dev-v1.1.json" "$KEEP" "$READY1" "$READY2" \
         "$JUDGE" "$COUNTS" "$M5/colab/pointers/taken.jsonl" "$R/stage145/data/school-probes.jsonl" \
         "$SOLE/sole/sole8" "$SOLE/sole/sole-probes.jsonl" "$SOLE/ll/five.sole.npy"; do
  [ -s "$f" ] || { echo "$f is not there"; exit 1; }
done
[ -e $SOLE/states/sole/done ] || { echo "the kept states $SOLE/states/sole are not there"; exit 1; }
NEW=0
if [ -s $SOLE/heads/first5.pt ] && [ -s $SOLE/heads/shuf5.pt ] && [ -s $SOLE/ll/shuf5.sole.npy ]; then NEW=1; fi
mkdir -p $DATA/states $DATA/ll $LOGS || exit 1
say() { echo "$(date -u +%H:%M:%S) $*"; }
free_gb() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }
disk_mb() { df --output=avail -BM . | tail -1 | tr -dc 0-9; }
gone() {  # gone PATH TAIL...: a folder or a file of this stage is removed, when its path ends as one of the tails
  python3 -c 'import os, shutil, sys
path = os.path.abspath(sys.argv[1])
assert "/stage169/" in path and any(path.endswith(tail) for tail in sys.argv[2:]), path
if os.path.isdir(path):
    shutil.rmtree(path)
elif os.path.exists(path):
    os.remove(path)' "$@"
}
build() {  # build ORDER...: the tables of the library for the two texts
  grep -q "library133 done\|library133 stopped" $LOGS/tables-$1.log 2>/dev/null && return 0
  OMP_NUM_THREADS=1 python3 $R/stage153/tables153.py --also $DATA/pick8-2 $DATA/pick8-3 -- --enwik8 "$E8" \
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
    set -- 32 12 8
  else
    build 32 24 16
    build 12 8
    set -- 32 12
  fi
  for g in "$@"; do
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

# the pages found second and third, the tables of the library for them, the states of the cell on them
if ! { [ -e $DATA/states/pick2/done ] && [ -e $DATA/states/pick3/done ]; }; then
  [ "$(disk_mb)" -ge "${MX_DISK:-6000}" ] || { echo "only $(disk_mb) MB of disk"; exit 1; }
  grep -q "^pick8-3: " $LOGS/text.log 2>/dev/null && [ -s $DATA/pick8-2 ] && [ -s $DATA/pick8-3 ] || python3 -I text169.py \
    --train "$SQUAD/train-v1.1.json" --dev "$SQUAD/dev-v1.1.json" --enwik8 "$E8" --taken $M5/colab/pointers/taken.jsonl \
    --probes $R/stage145/data/school-probes.jsonl --sole $SOLE/sole --ranks 2 3 --out $DATA > $LOGS/text.log 2>&1 \
    || { echo "text169.py failed: $LOGS/text.log"; exit 1; }
  say "the texts are made"
  tables || exit 1
  states pick2 $DATA/pick8-2 || exit 1
  states pick3 $DATA/pick8-3 || exit 1
  gone $DATA/tables /stage169/data/tables || exit 1
fi
[ -s $DATA/pick-probes-2.jsonl ] && [ -s $DATA/pick-probes-3.jsonl ] || { echo "the probes of the texts are not there"; exit 1; }
say "the states of the cell on the two texts are kept: $(du -sm $DATA/states | cut -f1) MB"
[ "${MX_ONLY:-}" = states ] && exit 0

# the devices read the two texts (sole8 is read in stage 168)
read2() {  # read2 NAME FIRST AGAIN TEXT
  grep -q "POINT148 .* reads " $LOGS/read-$1-$4.log 2>/dev/null && [ -s $DATA/ll/$1.$4.npy ] && return 0
  OMP_NUM_THREADS=1 python3 $R/stage148/point148.py read --first $2 --again $3 --counts $COUNTS \
    --states $DATA/states/$4 --out $DATA/ll/$1.$4.npy > $LOGS/read-$1-$4.log 2>&1
  grep -q "POINT148 .* reads " $LOGS/read-$1-$4.log
}
read2 five $READY1 $READY2 pick2 &
p1=$!
read2 five $READY1 $READY2 pick3 &
p2=$!
if [ $NEW = 1 ]; then
  read2 shuf5 $SOLE/heads/first5.pt $SOLE/heads/shuf5.pt pick2 &
  p3=$!
  read2 shuf5 $SOLE/heads/first5.pt $SOLE/heads/shuf5.pt pick3 &
  p4=$!
  wait $p1 $p2 $p3 $p4
else
  wait $p1 $p2
fi
for name in five $([ $NEW = 1 ] && echo shuf5); do
  for text in pick2 pick3; do
    [ -s $DATA/ll/$name.$text.npy ] || { echo "the reading failed: $LOGS/read-$name-$text.log"; exit 1; }
  done
done
say "the pages found second and third are read"

OMP_NUM_THREADS=4 python3 decide169.py --part dev > $LOGS/decision-dev.txt 2> $LOGS/decision-dev.err \
  || { echo "decide169.py failed: $LOGS/decision-dev.err"; exit 1; }
OMP_NUM_THREADS=4 python3 decide169.py > $LOGS/decision.txt 2> $LOGS/decision.err \
  || { echo "decide169.py failed: $LOGS/decision.err"; exit 1; }
cat $LOGS/decision.txt
say "run169 done"
