#!/bin/bash
# Stage 162: the reference reads what the device reads.  (1) alone8: every real question of the valid megabyte alone
# on its page (text162.py); the ready device (the cell with the library of 900 MB, whole-6, five) reads it.  (2) GPT-2
# small is taught as in stage 149 (tune162.py), its weights are kept, and it reads: the layout of the school, the
# questions alone, the pages a search found (find8 of stage 156), the edited pages (edit8 of stage 159) and, when
# stage 161 left them, the pages with holes above the question (study8).  The steps can be repeated: what is done is
# not done again.
#
#   MX_ENWIK8      the path of enwik8
#   MX_ENWIK9      the path of enwik9
#   MX_MEMORY      the memory of the 90 MB of enwik8 (cache-standard of stage 114)
#   MX_GPT         the folder with gpt2
#   MX_GPT_PYTHON  a python with transformers
E8=${MX_ENWIK8:?the path of enwik8}
E9=${MX_ENWIK9:?the path of enwik9}
MEM=${MX_MEMORY:?the memory of enwik8}
GPT=${MX_GPT:?the folder with gpt2}
GPTPY=${MX_GPT_PYTHON:?a python with transformers}
cd "$(dirname "$0")" || exit 1
R=..
M5=../..
KEEP=$M5/colab/cells/enwik8__rotate124-foreign-s256-depth2-dm-256-e33.keep
FIRST=$M5/colab/pointers/whole-6.pt
AGAIN=$M5/colab/pointers/five.pt
SCHOOL=$R/stage145/data/school8
PROBES=$R/stage145/data/school-probes.jsonl
COUNTS=$R/stage146/data/word-counts.npz
FIND=$R/stage156/data
EDIT=$R/stage159/data
STUDY=$R/stage161/data
DATA=data
LOGS=logs
FOREIGN=$DATA/tables/size-00900
for f in "$E8" "$E9" "$MEM/meta.json" "$GPT/gpt2/config.json" "$KEEP" "$FIRST" "$AGAIN" "$SCHOOL" "$PROBES" "$COUNTS" \
         "$FIND/find8" "$FIND/find-probes.jsonl" "$FIND/ll/five.find.npy" "$EDIT/edit8" "$EDIT/edit-probes.jsonl" \
         "$EDIT/ll/five.edit.npy"; do
  [ -s "$f" ] || { echo "$f is not there"; exit 1; }
done
"$GPTPY" -c "import transformers" || { echo "$GPTPY has no transformers"; exit 1; }
mkdir -p $DATA/ll $DATA/states $LOGS || exit 1
say() { echo "$(date -u +%H:%M:%S) $*"; }
free_gb() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }

grep -q "^alone8: " $LOGS/text162.log 2>/dev/null && [ -s $DATA/alone8 ] || python3 -I text162.py \
  --school "$SCHOOL" --probes "$PROBES" --out $DATA > $LOGS/text162.log 2>&1 \
  || { echo "text162.py failed: $LOGS/text162.log"; exit 1; }
say "the text is made"

build() {  # build ORDER...
  grep -q "library133 done\|library133 stopped" $LOGS/tables-$1.log 2>/dev/null && return 0
  OMP_NUM_THREADS=1 python3 $R/stage153/tables153.py --also $DATA/alone8 -- --enwik8 "$E8" --enwik9 "$E9" \
    --out $DATA/tables --orders "$@" > $LOGS/tables-$1.log 2>&1
}
if ! [ -e $DATA/states/alone/done ]; then
  if ! [ -e $DATA/tables/done ]; then
    if [ "$(free_gb)" -ge 12 ]; then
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
  OMP_NUM_THREADS=4 python3 $R/stage139/prepare139.py --text $DATA/alone8 --enwik8 "$E8" --source "$MEM" \
    --pairs-from "$KEEP" --cache $DATA/cache-alone > $LOGS/prepare-alone.log 2>&1 \
    || { echo "prepare139.py failed: $LOGS/prepare-alone.log"; exit 1; }
  OMP_NUM_THREADS=4 python3 $R/stage144/states144.py --keep "$KEEP" --out $DATA/states/alone --text $DATA/alone8 \
    --cache $DATA/cache-alone --foreign $FOREIGN --split test > $LOGS/states-alone.log 2>&1
  [ -e $DATA/states/alone/done ] || { echo "states144.py failed: $LOGS/states-alone.log"; exit 1; }
  python3 -c 'import os, shutil, sys
path = os.path.abspath(sys.argv[1])
assert os.path.basename(path) == "cache-alone" and os.path.isdir(path)
shutil.rmtree(path)' $DATA/cache-alone
  say "the states of the cell are kept: $(grep STATES144 $LOGS/states-alone.log | cut -c1-120)"
  # the tables are not needed any more: the disk is short
  python3 -c 'import os, shutil, sys
path = os.path.abspath(sys.argv[1])
assert path.endswith("/stage162/data/tables") and os.path.isdir(path)
shutil.rmtree(path)' $DATA/tables
fi

if ! grep -q "POINT148 .* reads " $LOGS/read-five-alone.log 2>/dev/null || ! [ -s $DATA/ll/five.alone.npy ]; then
  OMP_NUM_THREADS=4 python3 $R/stage148/point148.py read --first $FIRST --again $AGAIN --counts $COUNTS \
    --states $DATA/states/alone --out $DATA/ll/five.alone.npy > $LOGS/read-five-alone.log 2>&1
  grep -q "POINT148 .* reads " $LOGS/read-five-alone.log || { echo "the reading failed: $LOGS/read-five-alone.log"; exit 1; }
fi
say "the device has read the questions alone: $(grep "POINT148 .* reads " $LOGS/read-five-alone.log | cut -c1-150)"

MORE=""
if [ -s $STUDY/study8 ] && [ -s $STUDY/study-probes.jsonl ] && [ -s $STUDY/ll/five.study.npy ]; then
  MORE="--read study $STUDY/study8 $STUDY/study-probes.jsonl taught holes"
fi
if ! grep -q "TUNE162 done" $LOGS/tune162.log 2>/dev/null; then
  OMP_NUM_THREADS=4 "$GPTPY" -I tune162.py --model "$GPT/gpt2" --school "$SCHOOL" --probes "$PROBES" \
    --save $DATA/gpt162.pt --out $DATA --epochs 3 \
    --read school "$SCHOOL" "$PROBES" valid any \
    --read alone $DATA/alone8 $DATA/alone-probes.jsonl taught any \
    --read find $FIND/find8 $FIND/find-probes.jsonl taught all,valid \
    --read edit $EDIT/edit8 $EDIT/edit-probes.jsonl taught any $MORE >> $LOGS/tune162.log 2>&1
  grep -q "TUNE162 done" $LOGS/tune162.log || { echo "tune162.py failed: $LOGS/tune162.log"; exit 1; }
fi
say "the reference is taught and has read: $(grep "kept epoch" $LOGS/tune162.log | tail -n 1 | cut -c1-120)"

OMP_NUM_THREADS=4 python3 decide162.py > $LOGS/decision.txt 2> $LOGS/decision.err \
  || { echo "decide162.py failed: $LOGS/decision.err"; exit 1; }
cat $LOGS/decision.txt
say "run162 done"
