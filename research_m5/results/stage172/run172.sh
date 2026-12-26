#!/bin/bash
# Stage 172 (named in README): a judge taught in the layout of the deed, and the loop of the search.  Stage 169 said
# by rules that a judge kept apart cleans the answers by silence and does not choose the page, and saw with no rule
# that a loop in the order of the search adds a little.  Its judge (found of stage 158) was taught where a page holds
# up to five questions, on the first reading whole-6, and its pages were searched among the paragraphs of the real
# questions too.  Here a second reader of the same form (deed) is taught on the first reading of the device itself
# (first5) on four texts of text172.py: a question of a school alone under the paragraph a search found for it --
# first (three texts) or second and third (one text), searched among the paragraphs of the training set only.  The
# device (first5, shuf5) is not taught and its readings of sole8, pick8-2, pick8-3 are those of stages 168 and 169;
# only the judge changes.  The steps can be repeated: what is done is not done again.
#
#   MX_ENWIK8, MX_ENWIK9   the paths of enwik8 and enwik9
#   MX_MEMORY              the memory of the 90 MB of enwik8 (cache-standard of stage 114)
#   MX_SQUAD               the folder with train-v1.1.json and dev-v1.1.json
#   MX_ONLY=states         stop when the states of the cell on the four texts are kept
E8=${MX_ENWIK8:?the path of enwik8}
E9=${MX_ENWIK9:?the path of enwik9}
MEM=${MX_MEMORY:?the memory of enwik8}
SQUAD=${MX_SQUAD:?the folder with train-v1.1.json and dev-v1.1.json}
cd "$(dirname "$0")" || exit 1
R=..
M5=../..
KEEP=$M5/colab/cells/enwik8__rotate124-foreign-s256-depth2-dm-256-e33.keep
FIRST=$M5/colab/pointers/first5.pt
READER=$M5/colab/pointers/shuf5.pt
COUNTS=$R/stage146/data/word-counts.npz
SOLE=$R/stage168/data
PICK=$R/stage169/data
PLAIN=$R/stage144/data/states/plain
SCHOOL=$R/stage151/data
DATA=data
LOGS=logs
EPOCHS=6
for f in "$E8" "$E9" "$MEM/meta.json" "$SQUAD/train-v1.1.json" "$SQUAD/dev-v1.1.json" "$KEEP" "$FIRST" "$READER" \
         "$COUNTS" "$M5/colab/pointers/taken.jsonl" "$M5/colab/pointers/whole-6.pt" "$R/stage158/data/heads/found.pt" \
         "$R/stage145/data/school-probes.jsonl" "$SCHOOL/school-probes-2.jsonl" "$SCHOOL/school-probes-3.jsonl" \
         "$SCHOOL/school-probes-4.jsonl" "$SCHOOL/school-probes-5.jsonl" "$SOLE/sole/sole-probes.jsonl" \
         "$SOLE/ll/shuf5.sole.npy" "$PICK/pick-probes-2.jsonl" "$PICK/pick-probes-3.jsonl" "$PICK/ll/shuf5.pick2.npy" \
         "$PICK/ll/shuf5.pick3.npy"; do
  [ -s "$f" ] || { echo "$f is not there"; exit 1; }
done
for d in $SOLE/states/sole $PICK/states/pick2 $PICK/states/pick3 $PLAIN; do
  [ -e $d/done ] || { echo "the kept states $d are not there"; exit 1; }
done
mkdir -p $DATA/states $DATA/cache $DATA/heads $DATA/ll $LOGS || exit 1
say() { echo "$(date -u +%H:%M:%S) $*"; }
free_gb() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }
disk_mb() { df --output=avail -BM . | tail -1 | tr -dc 0-9; }
gone() {  # gone PATH TAIL...: a folder or a file of this stage is removed, when its path ends as one of the tails
  python3 -c 'import os, shutil, sys
path = os.path.abspath(sys.argv[1])
assert "/stage172/" in path and any(path.endswith(tail) for tail in sys.argv[2:]), path
if os.path.isdir(path):
    shutil.rmtree(path)
elif os.path.exists(path):
    os.remove(path)' "$@"
}
build() {  # build ORDER...: the tables of the library for the four texts
  grep -q "library133 done\|library133 stopped" $LOGS/tables-$1.log 2>/dev/null && return 0
  OMP_NUM_THREADS=1 python3 $R/stage153/tables153.py --also $DATA/deed8-1 $DATA/deed8-2 $DATA/deed8-3 $DATA/deed8-4 \
    -- --enwik8 "$E8" --enwik9 "$E9" --out $DATA/tables --orders "$@" > $LOGS/tables-$1.log 2>&1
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
  gone $DATA/cache-$name /data/cache-deed1 /data/cache-deed2 /data/cache-deed3 /data/cache-deed4 || return 1
  say "$name: the states of the cell are kept: $(grep STATES144 $LOGS/states-$name.log | cut -c1-120)"
}
taught() { grep -q "READER153 teach done" $LOGS/teach-deed.log 2>/dev/null && [ -s $DATA/heads/deed.pt ]; }

# the school of the judge: four texts, the tables of the library for them, the states of the cell on them
if ! taught && ! { [ -e $DATA/states/deed1/done ] && [ -e $DATA/states/deed2/done ] && [ -e $DATA/states/deed3/done ] \
                   && [ -e $DATA/states/deed4/done ]; }; then
  [ "$(disk_mb)" -ge "${MX_DISK:-8000}" ] || { echo "only $(disk_mb) MB of disk"; exit 1; }
  grep -q "^sole-dev-probes.jsonl: " $LOGS/text.log 2>/dev/null && [ -s $DATA/deed8-1 ] && [ -s $DATA/deed8-2 ] \
    && [ -s $DATA/deed8-3 ] && [ -s $DATA/deed8-4 ] || python3 -I text172.py \
    --train "$SQUAD/train-v1.1.json" --dev "$SQUAD/dev-v1.1.json" --enwik8 "$E8" --taken $M5/colab/pointers/taken.jsonl \
    --probes $R/stage145/data/school-probes.jsonl --text 1 $SCHOOL/school-probes-3.jsonl 1 \
    --text 2 $SCHOOL/school-probes-4.jsonl 1 --text 3 $SCHOOL/school-probes-5.jsonl 1 \
    --text 4 $SCHOOL/school-probes-2.jsonl 2,3 --sole $SOLE/sole --out $DATA > $LOGS/text.log 2>&1 \
    || { echo "text172.py failed: $LOGS/text.log"; exit 1; }
  say "the texts are made"
  tables || exit 1
  for n in 1 2 3 4; do
    states deed$n $DATA/deed8-$n || exit 1
  done
  gone $DATA/tables /stage172/data/tables || exit 1
fi
[ -s $DATA/sole-dev-probes.jsonl ] || { echo "the probes an epoch is chosen by are not there"; exit 1; }
taught || say "the states of the cell on the four texts are kept: $(du -sm $DATA/states | cut -f1) MB"
[ "${MX_ONLY:-}" = states ] && exit 0

# what the first reading gives is kept: the four texts, the pages found first for the real questions, plain text
collect() {  # collect NAME STATES [--share S]
  local name=$1 states=$2
  shift 2
  grep -q "POINT148 collect " $LOGS/collect-$name.log 2>/dev/null && [ -s $DATA/cache/$name.npz ] && return 0
  OMP_NUM_THREADS=1 python3 $R/stage148/point148.py collect --first $FIRST --counts $COUNTS \
    --states $states --out $DATA/cache/$name.npz "$@" > $LOGS/collect-$name.log 2>&1
  grep -q "POINT148 collect " $LOGS/collect-$name.log
}
if ! taught; then
  collect deed1 $DATA/states/deed1 &
  c1=$!
  collect deed2 $DATA/states/deed2 &
  c2=$!
  collect deed3 $DATA/states/deed3 &
  c3=$!
  wait $c1 $c2 $c3 || true
  collect deed4 $DATA/states/deed4 &
  c1=$!
  collect sole $SOLE/states/sole &
  c2=$!
  collect plain $PLAIN --share 0.3 &
  c3=$!
  wait $c1 $c2 $c3 || true
  for name in deed1 deed2 deed3 deed4 sole plain; do
    [ -s $DATA/cache/$name.npz ] || { echo "the first reading of $name is not kept: $LOGS/collect-$name.log"; exit 1; }
  done
  say "what the first reading gives is kept: $(du -sm $DATA/cache | cut -f1) MB"

  # the judge: a second reader of the form of five and shuf5; the epoch is chosen by the dev half of sole8
  OMP_NUM_THREADS=4 python3 $R/stage155/reader155.py --first $FIRST --counts $COUNTS \
    --school $DATA/states/deed1 $DATA/states/deed2 $DATA/states/deed3 $DATA/states/deed4 \
    --school-cache $DATA/cache/deed1.npz $DATA/cache/deed2.npz $DATA/cache/deed3.npz $DATA/cache/deed4.npz \
    --plain $PLAIN --plain-cache $DATA/cache/plain.npz --dev $SOLE/states/sole --dev-cache $DATA/cache/sole.npz \
    --probes $DATA/sole-dev-probes.jsonl --out $DATA/heads/deed.pt --hidden 128 --attend 0 --epochs $EPOCHS \
    --device cpu > $LOGS/teach-deed.log 2>&1
  taught || { echo "the teaching failed: $LOGS/teach-deed.log"; exit 1; }
fi
say "deed is taught: $(grep "teach done" $LOGS/teach-deed.log | cut -c1-160)"
gone $DATA/cache /stage172/data/cache || exit 1

# a look, no rule: the judge as a reader of the page found first
if ! { grep -q "POINT148 .* reads " $LOGS/read-deed-sole.log 2>/dev/null && [ -s $DATA/ll/deed.sole.npy ]; }; then
  OMP_NUM_THREADS=1 python3 $R/stage148/point148.py read --first $FIRST --again $DATA/heads/deed.pt --counts $COUNTS \
    --states $SOLE/states/sole --out $DATA/ll/deed.sole.npy > $LOGS/read-deed-sole.log 2>&1
  grep -q "POINT148 .* reads " $LOGS/read-deed-sole.log || { echo "the reading failed: $LOGS/read-deed-sole.log"; exit 1; }
fi
say "the judge has read the page found first"

OMP_NUM_THREADS=4 python3 decide172.py --part dev > $LOGS/decision-dev.txt 2> $LOGS/decision-dev.err \
  || { echo "decide172.py failed: $LOGS/decision-dev.err"; exit 1; }
OMP_NUM_THREADS=4 python3 decide172.py > $LOGS/decision.txt 2> $LOGS/decision.err \
  || { echo "decide172.py failed: $LOGS/decision.err"; exit 1; }
cat $LOGS/decision.txt
say "run172 done"
