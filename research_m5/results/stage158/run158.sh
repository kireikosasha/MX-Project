#!/bin/bash
# Stage 158 (named in README): the school of found pages, and the page the search puts second.
# A second reader of the form of stage 155 is taught on two school texts and on found8 (the questions of a third
# school text written after the paragraphs the search finds for them, right or not); it and the reader three of stage
# 155 read find8 of stage 156 and more8; the rules are decided by decide158.py.  Steps that are done are not repeated.
#   MX_ENWIK8   the path of enwik8
#   MX_ENWIK9   the path of enwik9
#   MX_SQUAD    the folder with train-v1.1.json and dev-v1.1.json
#   MX_MEMORY   the memory of the 90 MB of enwik8 (cache-standard of stage 114)
E8=${MX_ENWIK8:?the path of enwik8}
E9=${MX_ENWIK9:?the path of enwik9}
SQUAD=${MX_SQUAD:?the folder with train-v1.1.json and dev-v1.1.json}
MEM=${MX_MEMORY:?the memory of enwik8}
cd "$(dirname "$0")" || exit 1
R=..
M5=../..
KEEP=$M5/colab/cells/enwik8__rotate124-foreign-s256-depth2-dm-256-e33.keep
FIRST=$M5/colab/pointers/whole-6.pt
THREE=$R/stage155/data/heads/three.pt
TAKEN=$M5/colab/pointers/taken.jsonl
PROBES=$R/stage145/data/school-probes.jsonl
TAUGHT=$R/stage151/data/school-probes-3.jsonl
COUNTS=$R/stage146/data/word-counts.npz
FIND=$R/stage156/data
SCHOOL1=$R/stage145/data/states/squad-school
SCHOOL2=$R/stage151/data/states/school-2
VALID=$R/stage145/data/states/squad-valid
PLAIN=$R/stage144/data/states/plain
DATA=data
LOGS=logs
FOREIGN=$DATA/tables/size-00900
for f in "$E8" "$E9" "$SQUAD/train-v1.1.json" "$SQUAD/dev-v1.1.json" "$MEM/meta.json" "$KEEP" "$FIRST" "$THREE" \
         "$TAKEN" "$PROBES" "$TAUGHT" "$COUNTS" "$FIND/find-probes.jsonl"; do
  [ -s "$f" ] || { echo "$f is not there"; exit 1; }
done
for s in $SCHOOL1 $SCHOOL2 $VALID $PLAIN $FIND/states/find; do
  [ -e $s/done ] || { echo "the kept states $s are not there"; exit 1; }
done
mkdir -p $DATA/ll $DATA/states $DATA/cache $DATA/heads $LOGS || exit 1
say() { echo "$(date -u +%H:%M:%S) $*"; }
free_gb() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }

grep -q "^find-dev-probes.jsonl: " $LOGS/text158.log 2>/dev/null || python3 -I text158.py \
  --train "$SQUAD/train-v1.1.json" --dev "$SQUAD/dev-v1.1.json" --enwik8 "$E8" --taken "$TAKEN" --probes "$PROBES" \
  --school-probes "$TAUGHT" --find-probes "$FIND/find-probes.jsonl" --out $DATA > $LOGS/text158.log 2>&1 \
  || { echo "text158.py failed: $LOGS/text158.log"; exit 1; }
say "the texts are made"

build() {  # build ORDER...
  grep -q "library133 done\|library133 stopped" $LOGS/tables-$1.log 2>/dev/null && return 0
  OMP_NUM_THREADS=1 python3 $R/stage153/tables153.py --also $DATA/found8 $DATA/more8 -- --enwik8 "$E8" --enwik9 "$E9" \
    --out $DATA/tables --orders "$@" > $LOGS/tables-$1.log 2>&1
}
if ! [ -e $DATA/states/found/done ] || ! [ -e $DATA/states/more/done ]; then
  if ! [ -e $DATA/tables/done ]; then
    if [ "$(free_gb)" -ge 13 ]; then  # three processes: a process takes more than 4 GB of memory with two texts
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
  for text in found more; do
    [ -e $DATA/states/$text/done ] && continue
    OMP_NUM_THREADS=4 python3 $R/stage139/prepare139.py --text $DATA/${text}8 --enwik8 "$E8" --source "$MEM" \
      --pairs-from "$KEEP" --cache $DATA/cache-$text > $LOGS/prepare-$text.log 2>&1 \
      || { echo "prepare139.py failed: $LOGS/prepare-$text.log"; exit 1; }
    OMP_NUM_THREADS=4 python3 $R/stage144/states144.py --keep "$KEEP" --out $DATA/states/$text --text $DATA/${text}8 \
      --cache $DATA/cache-$text --foreign $FOREIGN --split test > $LOGS/states-$text.log 2>&1
    [ -e $DATA/states/$text/done ] || { echo "states144.py failed: $LOGS/states-$text.log"; exit 1; }
    python3 -c 'import os, shutil, sys
path = os.path.abspath(sys.argv[1])
assert os.path.basename(path) in ("cache-found", "cache-more") and os.path.isdir(path)
shutil.rmtree(path)' $DATA/cache-$text
    say "the states of the cell are kept: $(grep STATES144 $LOGS/states-$text.log | cut -c1-120)"
  done
  # the tables are not needed any more: the disk is short
  python3 -c 'import os, shutil, sys
path = os.path.abspath(sys.argv[1])
assert path.endswith("/stage158/data/tables") and os.path.isdir(path)
shutil.rmtree(path)' $DATA/tables
fi

collect() {  # collect TEXT STATES [--share S]
  local text=$1 states=$2
  shift 2
  grep -q "POINT148 collect " $LOGS/collect-$text.log 2>/dev/null && [ -s $DATA/cache/$text.npz ] && return 0
  OMP_NUM_THREADS=1 python3 $R/stage148/point148.py collect --first $FIRST --counts $COUNTS --states $states \
    --out $DATA/cache/$text.npz "$@" > $LOGS/collect-$text.log 2>&1
  grep -q "POINT148 collect " $LOGS/collect-$text.log
}
collect squad-school $SCHOOL1 &
c1=$!
collect school-2 $SCHOOL2 &
c2=$!
collect found $DATA/states/found &
c3=$!
wait $c1 $c2 $c3 || true
collect plain $PLAIN --share 0.3 &
c1=$!
collect squad-valid $VALID &
c2=$!
collect find $FIND/states/find &
c3=$!
wait $c1 $c2 $c3 || true
for text in squad-school school-2 found plain squad-valid find; do
  [ -s $DATA/cache/$text.npz ] || { echo "the first reading of $text is not kept: $LOGS/collect-$text.log"; exit 1; }
done
say "the first readings are kept"

if ! grep -q "READER153 teach done" $LOGS/teach-found.log 2>/dev/null || ! [ -s $DATA/heads/found.pt ]; then
  OMP_NUM_THREADS=4 python3 $R/stage155/reader155.py --first $FIRST --counts $COUNTS \
    --school $SCHOOL1 $SCHOOL2 $DATA/states/found \
    --school-cache $DATA/cache/squad-school.npz $DATA/cache/school-2.npz $DATA/cache/found.npz \
    --plain $PLAIN --plain-cache $DATA/cache/plain.npz --dev $VALID $FIND/states/find \
    --dev-cache $DATA/cache/squad-valid.npz $DATA/cache/find.npz --probes $PROBES $DATA/find-dev-probes.jsonl \
    --out $DATA/heads/found.pt --hidden 128 --attend 0 --epochs 6 --device cpu > $LOGS/teach-found.log 2>&1
  grep -q "READER153 teach done" $LOGS/teach-found.log || { echo "the teaching failed: $LOGS/teach-found.log"; exit 1; }
fi
say "found is taught: $(grep "teach done" $LOGS/teach-found.log | cut -c1-160)"

read2() {  # read2 NAME HEAD TEXT STATES
  grep -q "POINT148 .* reads " $LOGS/read-$1-$3.log 2>/dev/null && [ -s $DATA/ll/$1.$3.npy ] && return 0
  OMP_NUM_THREADS=1 python3 $R/stage148/point148.py read --first $FIRST --again $2 --counts $COUNTS --states $4 \
    --out $DATA/ll/$1.$3.npy > $LOGS/read-$1-$3.log 2>&1
  grep -q "POINT148 .* reads " $LOGS/read-$1-$3.log
}
if [ "$(free_gb)" -ge 12 ]; then
  read2 three $THREE find $FIND/states/find &
  r1=$!
  read2 found $DATA/heads/found.pt find $FIND/states/find &
  r2=$!
  read2 three $THREE more $DATA/states/more &
  r3=$!
  read2 found $DATA/heads/found.pt more $DATA/states/more &
  r4=$!
  wait $r1 $r2 $r3 $r4 || true
else
  read2 three $THREE find $FIND/states/find &
  r1=$!
  read2 found $DATA/heads/found.pt find $FIND/states/find &
  r2=$!
  wait $r1 $r2 || true
  read2 three $THREE more $DATA/states/more &
  r1=$!
  read2 found $DATA/heads/found.pt more $DATA/states/more &
  r2=$!
  wait $r1 $r2 || true
fi
for name in three found; do
  for text in find more; do
    [ -s $DATA/ll/$name.$text.npy ] || { echo "the reading failed: $LOGS/read-$name-$text.log"; exit 1; }
  done
done
say "the readings are done"

python3 decide158.py --part dev > $LOGS/decision-dev.txt 2>&1 || { echo "decide158.py failed: $LOGS/decision-dev.txt"; exit 1; }
python3 decide158.py > $LOGS/decision.txt 2>&1 || { echo "decide158.py failed: $LOGS/decision.txt"; exit 1; }
cat $LOGS/decision.txt
say "run158 done"
