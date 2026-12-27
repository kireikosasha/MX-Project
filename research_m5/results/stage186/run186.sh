#!/bin/bash
# Stage 186: how wide the cell must be for the device to answer.  The device without the pointers (stage 179) is the
# cell dm-256 and the reader blind over its states.  Stage 129 taught two narrower cells by the same recipe (dm-128,
# dm-64: 33 epochs, the same memory of the library).  Here each of them reads the five school texts and the two
# texts of the test (the questions alone under their pages, and under the page a search found), a reader of the
# shape of blind is taught over its states exactly as blind was (span177.py teach --attend 24 --blind, five epochs,
# the epoch chosen by the dev half of the questions alone), and gives its answers; decide186.py reads the rules of
# README next to the answers blind gave on dm-256 (stage 177).
#
# No pointer is asked anywhere: free186.py keeps what blind reads of a text (the words of the page, the numbers of
# the search, the runs that are the answer) with no pointer -- the pointers of the device were taught on the states
# of dm-256 and cannot be asked on another cell.  Before anything else the run checks this on a text the cell
# dm-256 has read with the pointers (the widest library of stage 185): the file kept without the pointers must hold
# the same as the file kept with them, and blind must give the same answers from it.
#
#   MX_ENWIK8, MX_ENWIK9   the paths of enwik8 and enwik9
#   MX_MEMORY              the memory of the 90 MB of enwik8 (cache-standard of stage 114)
#   MX_SQUAD               the folder with train-v1.1.json and dev-v1.1.json
#   MX_CHECK               where the text of the check stands (default: ../stage185/data)
#   MX_DISK                MB of disk the tables and the states need (default 12000)
#   MX_CHECK_ONLY=1        only the check (the states of the text of the check may be removed after it)
#   MX_SMALL=1             a trial: the check, the texts, the tables, the states and what the search gives are
#                          those of the run and stay for it; the readers are taught 30 blocks of one epoch and read
#                          the dev half only, in data-small and logs-small; no rule is read
E8=${MX_ENWIK8:?the path of enwik8}
E9=${MX_ENWIK9:?the path of enwik9}
MEM=${MX_MEMORY:?the memory of enwik8}
SQUAD=${MX_SQUAD:?the folder with the files of SQuAD}
cd "$(dirname "$0")" || exit 1
R=..
COUNTS=$R/stage146/data/word-counts.npz
ALONE=$R/stage162/data
SOLE=$R/stage168/data/sole
ONE=$R/stage164/data
GOLD=$R/stage175/data/gold.json
BLIND=$R/stage177/data/heads/blind.pt
CHECK=${MX_CHECK:-$R/stage185/data}
WIDTHS="128 64"
TEXTS="t1 t2 t3 t4 t5 alone sole"
keep_of() { echo "$R/stage129/data/models/enwik8__rotate124-foreign-s$1-depth2-dm-$1-e33.keep"; }
DATA=data   # what the trial and the run both stand on
LOGS=logs
if [ "${MX_SMALL:-0}" = 1 ]; then
  SDATA=data-small; SLOGS=logs-small; EPOCHS=1; TRIAL="--blocks 30"; PART="--part dev"; SMALL="--trial"
else
  SDATA=data; SLOGS=logs; EPOCHS=5; TRIAL=""; PART=""; SMALL=""
fi
for f in "$COUNTS" "$BLIND"; do
  [ -s "$f" ] || { echo "$f is not there"; exit 1; }
done
mkdir -p $DATA/check $DATA/states $DATA/cache $LOGS $SDATA/heads $SDATA/answers $SLOGS || exit 1
say() { echo "$(date -u +%H:%M:%S) $*"; }
free_gb() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }
disk_mb() { df --output=avail -BM . | tail -1 | tr -dc 0-9; }
gone() {  # gone PATH TAIL...: a folder or a file of this stage is removed, when its path ends as one of the tails
  python3 -c 'import os, shutil, sys
path = os.path.abspath(sys.argv[1])
assert "/stage186/" in path and any(path.endswith(tail) for tail in sys.argv[2:]), path
if os.path.isdir(path):
    shutil.rmtree(path)
elif os.path.exists(path):
    os.remove(path)' "$@"
}
probes_of() {  # probes_of NAME: the probes of a text
  case "$1" in
    t1) echo $ONE/shuf-probes.jsonl;;
    alone) echo $ALONE/alone-probes.jsonl;;
    sole) echo $SOLE/sole-probes.jsonl;;
    *) echo $DATA/$1/shuf-probes.jsonl;;
  esac
}
text_of() {  # text_of NAME: the text
  case "$1" in
    t1) echo $ONE/shuf8;;
    alone) echo $ALONE/alone8;;
    sole) echo $SOLE/sole8;;
    *) echo $DATA/$1/shuf8;;
  esac
}

# 1. the check: what blind reads of a text is the same with the pointers and without, and so are its answers
if ! grep -q "FREE186 agree: the same answer at" $LOGS/check-agree.log 2>/dev/null; then
  for f in $CHECK/cache/wide.npz $CHECK/wide-probes.jsonl $CHECK/answers/blind.wide.jsonl; do
    [ -s "$f" ] || { echo "the check has no $f"; exit 1; }
  done
  [ -e $CHECK/states/wide/done ] || { echo "the check has no states of the cell in $CHECK/states/wide"; exit 1; }
  OMP_NUM_THREADS=2 python3 free186.py collect --prefix --relative --counts $COUNTS --states $CHECK/states/wide \
    --probes $CHECK/wide-probes.jsonl --out $DATA/check/wide.npz > $LOGS/check-collect.log 2>&1 \
    || { echo "free186.py collect failed: $LOGS/check-collect.log"; exit 1; }
  python3 free186.py same --cache $DATA/check/wide.npz --with $CHECK/cache/wide.npz > $LOGS/check-same.log 2>&1 \
    || { echo "the file kept without the pointers is not the same: $LOGS/check-same.log"; exit 1; }
  OMP_NUM_THREADS=4 python3 $R/stage177/span177.py read --span $BLIND --counts $COUNTS --states $CHECK/states/wide \
    --cache $DATA/check/wide.npz --device cpu --out $DATA/check/blind.wide.jsonl > $LOGS/check-read.log 2>&1 \
    || { echo "span177.py read failed: $LOGS/check-read.log"; exit 1; }
  python3 free186.py agree --answers $DATA/check/blind.wide.jsonl --with $CHECK/answers/blind.wide.jsonl \
    > $LOGS/check-agree.log 2>&1 || { echo "the answers are not the same: $LOGS/check-agree.log"; exit 1; }
fi
say "the check: $(grep "FREE186 same" $LOGS/check-same.log | sed 's/.*FREE186 same: //' | cut -c1-200)"
say "the check: $(grep "FREE186 agree" $LOGS/check-agree.log | sed 's/.*FREE186 agree: //' | cut -c1-200)"
if [ "${MX_CHECK_ONLY:-0}" = 1 ]; then
  say "run186: the check alone is done"
  exit 0
fi

for f in "$E8" "$E9" "$MEM/meta.json" "$GOLD" "$(keep_of 128)" "$(keep_of 64)" \
         "$SQUAD/train-v1.1.json" "$SQUAD/dev-v1.1.json" "$ALONE/alone8" "$ALONE/alone-probes.jsonl" \
         "$SOLE/sole8" "$SOLE/sole-probes.jsonl" "$ONE/shuf8" "$ONE/shuf-probes.jsonl" \
         "$R/stage145/data/school8" "$R/stage145/data/school-probes.jsonl" "$R/stage139/data/probes.jsonl" \
         "$R/stage177/data/answers/blind.alone.jsonl" "$R/stage177/data/answers/blind.sole.jsonl" \
         "$R/stage129/logs/enwik8__rotate124-foreign-s128-depth2-dm-128-e33.log" \
         "$R/stage129/logs/enwik8__rotate124-foreign-s64-depth2-dm-64-e33.log"; do
  [ -s "$f" ] || { echo "$f is not there"; exit 1; }
done
for n in 2 3 4 5; do
  [ -s $R/stage168/data/t$n/shuf-probes.jsonl ] || { echo "the probes of the school text $n are not there"; exit 1; }
done

# 2. the cells: the same pairs of brackets, so one memory of a text serves both
python3 -c 'import sys, torch
a, b = ([tuple(p) for p in torch.load(f, weights_only=True, map_location="cpu")["pairs"]] for f in sys.argv[1:3])
assert a == b, (a, b)' "$(keep_of 128)" "$(keep_of 64)" || { echo "the two cells do not share their pairs"; exit 1; }

kept_all() {  # what the search gives is kept for every text and every width
  local w name
  for w in $WIDTHS; do
    for name in $TEXTS; do
      grep -q "FREE186 collect " $LOGS/collect-c$w-$name.log 2>/dev/null && [ -s $DATA/cache/c$w/$name.npz ] \
        && [ -e $DATA/states/c$w/$name/done ] || return 1
    done
  done
}

# 3. the school texts 2..5, made again as stage 175 made them (the same as in stage 168)
texts_there() { for n in 2 3 4 5; do [ -s $DATA/t$n/shuf8 ] && [ -s $DATA/t$n/shuf-probes.jsonl ] || return 1; done; }
if ! kept_all && ! texts_there; then
  grep -q "^more schools: " $LOGS/text151.log 2>/dev/null && [ -d $DATA/school ] || python3 -I $R/stage151/text151.py \
    --train "$SQUAD/train-v1.1.json" --dev "$SQUAD/dev-v1.1.json" --taken $R/stage139/data/probes.jsonl \
    --school $R/stage145/data/school8 --probes $R/stage145/data/school-probes.jsonl --out $DATA/school \
    > $LOGS/text151.log 2>&1 || { echo "text151.py failed: $LOGS/text151.log"; exit 1; }
  for n in 2 3 4 5; do
    grep -q "^shuf8: " $LOGS/text-$n.log 2>/dev/null && [ -s $DATA/t$n/shuf8 ] || python3 -I $R/stage164/text164.py \
      --school $DATA/school/school8-$n --probes $DATA/school/school-probes-$n.jsonl --out $DATA/t$n \
      > $LOGS/text-$n.log 2>&1 || { echo "text164.py failed: $LOGS/text-$n.log"; exit 1; }
    cmp -s $DATA/t$n/shuf-probes.jsonl $R/stage168/data/t$n/shuf-probes.jsonl \
      || { echo "the school text $n is not the text of stage 168"; exit 1; }
  done
  gone $DATA/school /stage186/data/school || exit 1
  say "the school texts 2..5 are made again, the same as in stage 168"
fi

# 4. the tables of the library and the states of the two cells on the seven texts
build() {  # build ORDER...: the tables of the library for the texts of $ALSO
  grep -q "library133 done\|library133 stopped" $LOGS/tables-$1.log 2>/dev/null && return 0
  OMP_NUM_THREADS=1 python3 $R/stage153/tables153.py --also $ALSO -- --enwik8 "$E8" --enwik9 "$E9" \
    --out $DATA/tables --orders "$@" > $LOGS/tables-$1.log 2>&1
}
tables() {  # all the orders, in data/tables; three builders side by side when the memory lets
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
states() {  # states NAME: the states of the two cells on the pages of a text (one memory of the text for both)
  local name=$1 text w need=0
  text=$(text_of $name)
  for w in $WIDTHS; do
    [ -e $DATA/states/c$w/$name/done ] || need=1
  done
  [ $need = 0 ] && return 0
  OMP_NUM_THREADS=4 python3 $R/stage139/prepare139.py --text $text --enwik8 "$E8" --source "$MEM" \
    --pairs-from "$(keep_of 128)" --cache $DATA/cache-$name > $LOGS/prepare-$name.log 2>&1 \
    || { echo "prepare139.py failed: $LOGS/prepare-$name.log"; return 1; }
  for w in $WIDTHS; do
    OMP_NUM_THREADS=4 python3 $R/stage144/states144.py --keep "$(keep_of $w)" --out $DATA/states/c$w/$name \
      --text $text --cache $DATA/cache-$name --foreign $DATA/tables/size-00900 --split test \
      > $LOGS/states-c$w-$name.log 2>&1
    [ -e $DATA/states/c$w/$name/done ] || { echo "states144.py failed: $LOGS/states-c$w-$name.log"; return 1; }
    say "dm-$w, $name: $(grep STATES144 $LOGS/states-c$w-$name.log | sed 's/.*STATES144 //' | cut -c1-110)"
  done
  gone $DATA/cache-$name /data/cache-t1 /data/cache-t2 /data/cache-t3 /data/cache-t4 /data/cache-t5 \
    /data/cache-alone /data/cache-sole || return 1
}
collect() {  # collect WIDTH NAME: what the search gives at the answers of a text (no pointer)
  local w=$1 name=$2
  grep -q "FREE186 collect " $LOGS/collect-c$w-$name.log 2>/dev/null && [ -s $DATA/cache/c$w/$name.npz ] && return 0
  OMP_NUM_THREADS=1 python3 free186.py collect --prefix --relative --counts $COUNTS \
    --states $DATA/states/c$w/$name --probes "$(probes_of $name)" --out $DATA/cache/c$w/$name.npz \
    > $LOGS/collect-c$w-$name.log 2>&1
  grep -q "FREE186 collect " $LOGS/collect-c$w-$name.log
}
if ! kept_all; then
  [ "$(disk_mb)" -ge "${MX_DISK:-12000}" ] || [ -e $DATA/tables/done ] \
    || { echo "only $(disk_mb) MB of disk for the tables and the states"; exit 1; }
  ALSO=""
  for name in $TEXTS; do
    ALSO="$ALSO $(text_of $name)"
  done
  tables || exit 1
  for name in $TEXTS; do
    states $name || exit 1
  done
  gone $DATA/tables /stage186/data/tables || exit 1
  say "the states of the two cells on the seven texts are kept: $(du -sm $DATA/states | cut -f1) MB"
  for w in $WIDTHS; do
    mkdir -p $DATA/cache/c$w
    collect $w t1 &
    c1=$!
    collect $w t2 &
    c2=$!
    collect $w t3 &
    c3=$!
    collect $w t4 &
    c4=$!
    wait $c1 $c2 $c3 $c4 || true
    collect $w t5 &
    c1=$!
    collect $w alone &
    c2=$!
    collect $w sole &
    c3=$!
    wait $c1 $c2 $c3 || true
  done
  kept_all || { echo "what the search gives is not kept: $LOGS/collect-*.log"; exit 1; }
fi
for w in $WIDTHS; do
  for name in $TEXTS; do
    say "dm-$w: $(grep "FREE186 collect " $LOGS/collect-c$w-$name.log | sed 's/.*FREE186 collect //' | cut -c1-150)"
  done
done

# 5. a reader of the shape of blind over each cell, taught as blind was
teach() {  # teach WIDTH
  local w=$1 name schools="" caches=""
  for name in t1 t2 t3 t4 t5; do
    schools="$schools $DATA/states/c$w/$name"
    caches="$caches $DATA/cache/c$w/$name.npz"
  done
  grep -q "SPAN177 teach done" $SLOGS/teach-c$w.log 2>/dev/null && [ -s $SDATA/heads/c$w.pt ] && return 0
  OMP_NUM_THREADS=2 python3 $R/stage177/span177.py teach --counts $COUNTS --school $schools --school-cache $caches \
    --dev $DATA/states/c$w/alone --dev-cache $DATA/cache/c$w/alone.npz --gold $GOLD --epochs $EPOCHS $TRIAL \
    --device cpu --out $SDATA/heads/c$w.pt --attend 24 --blind > $SLOGS/teach-c$w.log 2>&1
  grep -q "SPAN177 teach done" $SLOGS/teach-c$w.log && [ -s $SDATA/heads/c$w.pt ]
}
teach 128 &
t1=$!
teach 64 &
t2=$!
wait $t1 $t2 || true
for w in $WIDTHS; do
  grep -q "SPAN177 teach done" $SLOGS/teach-c$w.log && [ -s $SDATA/heads/c$w.pt ] \
    || { echo "the teaching failed: $SLOGS/teach-c$w.log"; exit 1; }
  say "dm-$w: $(grep "SPAN177 teach on" $SLOGS/teach-c$w.log | sed 's/.*: a third reader/a third reader/' | cut -c1-150)"
  say "dm-$w: $(grep "teach done" $SLOGS/teach-c$w.log | sed 's/.*SPAN177 //' | cut -c1-110)"
done

# 6. the answers: the questions alone under their pages, and under the page a search found
answer() {  # answer WIDTH TEXT
  grep -q "SPAN177 c$1.pt reads " $SLOGS/read-c$1-$2.log 2>/dev/null && [ -s $SDATA/answers/c$1.$2.jsonl ] && return 0
  OMP_NUM_THREADS=1 python3 $R/stage177/span177.py read --span $SDATA/heads/c$1.pt --counts $COUNTS \
    --states $DATA/states/c$1/$2 --cache $DATA/cache/c$1/$2.npz --device cpu --out $SDATA/answers/c$1.$2.jsonl \
    $PART > $SLOGS/read-c$1-$2.log 2>&1
  grep -q "SPAN177 c$1.pt reads " $SLOGS/read-c$1-$2.log && [ -s $SDATA/answers/c$1.$2.jsonl ]
}
answer 128 alone &
a1=$!
answer 128 sole &
a2=$!
answer 64 alone &
a3=$!
answer 64 sole &
a4=$!
wait $a1 $a2 $a3 $a4 || true
for w in $WIDTHS; do
  for text in alone sole; do
    grep -q "SPAN177 c$w.pt reads " $SLOGS/read-c$w-$text.log && [ -s $SDATA/answers/c$w.$text.jsonl ] \
      || { echo "the reading failed: $SLOGS/read-c$w-$text.log"; exit 1; }
  done
done

python3 decide186.py --answers $SDATA/answers --base $R/stage177/data/answers --gold $GOLD --logs $LOGS \
  --teach $SLOGS --cells $R/stage129/logs $SMALL > $SLOGS/decision.txt 2> $SLOGS/decision.err \
  || { echo "decide186.py failed: $SLOGS/decision.err"; exit 1; }
cat $SLOGS/decision.txt
if [ "${MX_SMALL:-0}" = 1 ]; then
  say "run186 small done: the readers have not read the test half"
else
  say "run186 done"
fi
