#!/bin/bash
# Stage 156 (named in README before the run): the device finds its page itself.  The real questions of the school of
# stage 145 are written after the paragraph a search with no weights found (text156.py over search156.py), and the
# ready device of the notebook (the cell, whole-6, five) reads them with the library of the 900 MB of enwik9.  The
# programs of the earlier stages are run unchanged, as chain153.sh runs them:
#   the tables of the library for the new text (stage153/tables153.py);
#   its features from the memory of enwik8 (stage139/prepare139.py) and the states of the cell on its pages
#   (stage144/states144.py);
#   the two readings (stage146/point146.py read, stage148/point148.py read).
# decide156.py answers by the rules.  The dev half is decided first: if its control (the pages given: the numbers of
# the school again) is not repeated, the test half is not decided.
# MX_ENWIK8, MX_ENWIK9: the two files.  MX_SQUAD: the folder with train-v1.1.json and dev-v1.1.json.  MX_MEMORY: the
# memory of enwik8.  MX_QUICK=1: a trial -- the library is 90 MB of enwik9, the folders are data-small and
# logs-small, only the dev half is decided and its control is not judged.
E8=${MX_ENWIK8:?the path of enwik8}
E9=${MX_ENWIK9:?the path of enwik9}
SQUAD=${MX_SQUAD:?the folder with train-v1.1.json and dev-v1.1.json}
MEM=${MX_MEMORY:?the memory of enwik8}
QUICK=${MX_QUICK:-0}
cd "$(dirname "$0")" || exit 1
R=..
M5=../..
KEEP=$M5/colab/cells/enwik8__rotate124-foreign-s256-depth2-dm-256-e33.keep
FIRST=$M5/colab/pointers/whole-6.pt
AGAIN=$M5/colab/pointers/five.pt
TAKEN=$M5/colab/pointers/taken.jsonl
PROBES=$R/stage145/data/school-probes.jsonl
COUNTS=$R/stage146/data/word-counts.npz
if [ "$QUICK" = 1 ]; then
  DATA=data-small
  LOGS=logs-small
  SIZES="--sizes 90 --last 90"
  FOREIGN=$DATA/tables/size-00090
else
  DATA=data
  LOGS=logs
  SIZES=""
  FOREIGN=$DATA/tables/size-00900
fi
for f in "$E8" "$E9" "$SQUAD/train-v1.1.json" "$SQUAD/dev-v1.1.json" "$MEM/meta.json" "$KEEP" "$FIRST" "$AGAIN" \
         "$TAKEN" "$PROBES" "$COUNTS"; do
  [ -s "$f" ] || { echo "$f is not there"; exit 1; }
done
mkdir -p $DATA/ll $DATA/states $LOGS || exit 1
say() { echo "$(date -u +%H:%M:%S) $*"; }
free_gb() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }

# the text: the questions after the paragraphs that were found
grep -q "^find8: " $LOGS/text156.log 2>/dev/null || python3 -I text156.py --train "$SQUAD/train-v1.1.json" \
  --dev "$SQUAD/dev-v1.1.json" --enwik8 "$E8" --taken "$TAKEN" --probes "$PROBES" --out $DATA > $LOGS/text156.log 2>&1 \
  || { echo "text156.py failed: $LOGS/text156.log"; exit 1; }
say "the text is made"

# the tables of the library for the text: one pass over enwik9
build() {  # build ORDER...
  grep -q "library133 done\|library133 stopped" $LOGS/tables-$1.log 2>/dev/null && return 0
  OMP_NUM_THREADS=1 python3 $R/stage153/tables153.py --also $DATA/find8 -- --enwik8 "$E8" --enwik9 "$E9" \
    --out $DATA/tables --orders "$@" $SIZES > $LOGS/tables-$1.log 2>&1
}
if ! [ -e $DATA/tables/done ]; then
  if [ "$(free_gb)" -ge 11 ]; then  # three processes: a process takes up to 4 GB of memory
    build 32 24 16 &
    p1=$!
    build 12 &
    p2=$!
    build 8 &
    p3=$!
    wait $p1 $p2 $p3
    GROUPS_OF="32 12 8"
  else
    build 32 24 16
    build 12 8
    GROUPS_OF="32 12"
  fi
  for g in $GROUPS_OF; do
    grep -q "library133 done\|library133 stopped" $LOGS/tables-$g.log || { echo "the tables failed: $LOGS/tables-$g.log"; exit 1; }
  done
  for k in 8 12 16 24 32; do
    [ -s $FOREIGN/order-$k.pair.npy ] || { echo "no table of order $k in $FOREIGN"; exit 1; }
  done
  touch $DATA/tables/done
fi
say "the tables of the library: $(cat $FOREIGN/bytes.txt) bytes of enwik9 counted"

# the cell reads the pages once
if ! [ -e $DATA/states/find/done ]; then
  OMP_NUM_THREADS=4 python3 $R/stage139/prepare139.py --text $DATA/find8 --enwik8 "$E8" --source "$MEM" \
    --pairs-from "$KEEP" --cache $DATA/cache-find > $LOGS/prepare.log 2>&1 || { echo "prepare139.py failed: $LOGS/prepare.log"; exit 1; }
  OMP_NUM_THREADS=4 python3 $R/stage144/states144.py --keep "$KEEP" --out $DATA/states/find --text $DATA/find8 \
    --cache $DATA/cache-find --foreign $FOREIGN --split test > $LOGS/states.log 2>&1
  [ -e $DATA/states/find/done ] || { echo "states144.py failed: $LOGS/states.log"; exit 1; }
  python3 -c 'import os, shutil, sys
path = os.path.abspath(sys.argv[1])
assert os.path.basename(path) == "cache-find" and os.path.isdir(path)
shutil.rmtree(path)' $DATA/cache-find
fi
say "the states of the cell are kept: $(grep STATES144 $LOGS/states.log | cut -c1-120)"

# the two readings
if ! grep -q "POINT146 .* reads " $LOGS/read-whole-6.log 2>/dev/null || ! [ -s $DATA/ll/whole-6.find.npy ]; then
  OMP_NUM_THREADS=1 python3 $R/stage146/point146.py read --counts $COUNTS --states $DATA/states/find --head $FIRST \
    --out $DATA/ll/whole-6.find.npy > $LOGS/read-whole-6.log 2>&1 &
  r1=$!
else
  r1=""
fi
if ! grep -q "POINT148 .* reads " $LOGS/read-five.log 2>/dev/null || ! [ -s $DATA/ll/five.find.npy ]; then
  OMP_NUM_THREADS=1 python3 $R/stage148/point148.py read --first $FIRST --again $AGAIN --counts $COUNTS \
    --states $DATA/states/find --out $DATA/ll/five.find.npy > $LOGS/read-five.log 2>&1 &
  r2=$!
else
  r2=""
fi
[ -n "$r1$r2" ] && wait $r1 $r2
grep -q "POINT146 .* reads " $LOGS/read-whole-6.log || { echo "the first reading failed: $LOGS/read-whole-6.log"; exit 1; }
grep -q "POINT148 .* reads " $LOGS/read-five.log || { echo "the second reading failed: $LOGS/read-five.log"; exit 1; }
say "the readings are done"

# the answers: the dev half first
if [ "$QUICK" = 1 ]; then
  python3 decide156.py --data $DATA --part dev --trial > $LOGS/decision-dev.txt 2>&1 || { echo "decide156.py failed"; exit 1; }
  cat $LOGS/decision-dev.txt
  say "run156 trial done"
  exit 0
fi
python3 decide156.py --data $DATA --part dev > $LOGS/decision-dev.txt 2>&1 || { echo "decide156.py failed: $LOGS/decision-dev.txt"; exit 1; }
if ! grep -q "^  the control: .*: repeated$" $LOGS/decision-dev.txt; then
  echo "the control of the dev half is not repeated: the test half is not decided"
  grep "^  the control" $LOGS/decision-dev.txt
  exit 1
fi
python3 decide156.py --data $DATA > $LOGS/decision.txt 2>&1 || { echo "decide156.py failed: $LOGS/decision.txt"; exit 1; }
cat $LOGS/decision.txt
say "run156 done"
