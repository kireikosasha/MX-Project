#!/bin/bash
# Stage 204: the breadth of the device by the width of its cell.  Stage 186 taught a reader of the shape of blind
# over each of the two narrow cells of stage 129 (dm-128, dm-64) and asked it the questions of SQuAD.  Here the same
# two cells read the two texts of stage 188 (the questions of five other sets alone under their paragraphs), the
# readers of stage 186 answer them as they are, and decide204.py reads the rules of README next to the answers the
# device gives over dm-256 (blind, stages 177 and 188): does the device keep more of its home answers on the
# questions of other people when its cell is wider?  Nothing is taught.  The steps can be repeated.
#
#   MX_ENWIK8, MX_ENWIK9   the paths of enwik8 and enwik9
#   MX_MEMORY              the memory of the 90 MB of enwik8 (cache-standard of stage 114)
#   MX_DISK                MB of disk the tables and the states need (default 7000)
#   MX_SMALL=1             a trial: the tables and the states of the cells are made as in the run and stay for it;
#                          the readers answer the dev parts only, in data-small and logs-small; no rule is read
E8=${MX_ENWIK8:?the path of enwik8}
E9=${MX_ENWIK9:?the path of enwik9}
MEM=${MX_MEMORY:?the memory of enwik8}
cd "$(dirname "$0")" || exit 1
R=..
COUNTS=$R/stage146/data/word-counts.npz
GOLD=$R/stage175/data/gold.json
OTHER=$R/stage188/data
NARROW=$R/stage186/data          # heads/c128.pt, heads/c64.pt, answers/c128.alone.jsonl, answers/c64.alone.jsonl
WIDE=$R/stage199/data/answers    # blind.alone.jsonl, blind.o1.jsonl, blind.o2.jsonl: the device over dm-256
WIDTHS="128 64"
TEXTS="o1 o2"
keep_of() { echo "$R/stage129/data/models/enwik8__rotate124-foreign-s$1-depth2-dm-$1-e33.keep"; }
BASE=data   # what the trial and the run both stand on: the states of the cells, what a reader takes
BLOGS=logs
if [ "${MX_SMALL:-0}" = 1 ]; then
  DATA=data-small; LOGS=logs-small; PART="--part dev"; TRIAL="--trial"
else
  DATA=data; LOGS=logs; PART=""; TRIAL=""
fi
for f in "$E8" "$E9" "$MEM/meta.json" "$COUNTS" "$GOLD" "$(keep_of 128)" "$(keep_of 64)" \
         "$OTHER/other8-1" "$OTHER/other8-2" "$OTHER/other-probes-1.jsonl" "$OTHER/other-probes-2.jsonl" \
         "$OTHER/gold.json" "$WIDE/blind.alone.jsonl" "$WIDE/blind.o1.jsonl" "$WIDE/blind.o2.jsonl" \
         "$NARROW/heads/c128.pt" "$NARROW/heads/c64.pt" "$NARROW/answers/c128.alone.jsonl" \
         "$NARROW/answers/c64.alone.jsonl" "$R/stage186/logs/decision.txt" "$R/stage186/logs/check-agree.log"; do
  [ -s "$f" ] || { echo "$f is not there"; exit 1; }
done
grep -q "^  S: " $R/stage186/logs/decision.txt || { echo "stage 186 has no decision: its readers are not taught"; exit 1; }
grep -q "FREE186 agree: the same answer at" $R/stage186/logs/check-agree.log \
  || { echo "the check of the collect without pointers (stage 186) has not passed"; exit 1; }
mkdir -p $BASE/states $BASE/cache $DATA/answers $LOGS $BLOGS || exit 1
say() { echo "$(date -u +%H:%M:%S) $*"; }
free_gb() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }
disk_mb() { df --output=avail -BM . | tail -1 | tr -dc 0-9; }
gone() {  # gone PATH TAIL...: a folder or a file of this stage is removed, when its path ends as one of the tails
  python3 -c 'import os, shutil, sys
path = os.path.abspath(sys.argv[1])
assert "/stage204/" in path and any(path.endswith(tail) for tail in sys.argv[2:]), path
if os.path.isdir(path):
    shutil.rmtree(path)
elif os.path.exists(path):
    os.remove(path)' "$@"
}
text_of() {  # text_of NAME: the text
  case "$1" in
    o1) echo "$OTHER/other8-1";;
    o2) echo "$OTHER/other8-2";;
  esac
}
probes_of() {  # probes_of NAME: where the answers stand in the text
  case "$1" in
    o1) echo "$OTHER/other-probes-1.jsonl";;
    o2) echo "$OTHER/other-probes-2.jsonl";;
  esac
}
kept_all() {  # the states of the two cells and what a reader takes are kept for the two texts
  local w name
  for w in $WIDTHS; do
    for name in $TEXTS; do
      grep -q "FREE186 collect " $BLOGS/collect-c$w-$name.log 2>/dev/null && [ -s $BASE/cache/c$w/$name.npz ] \
        && [ -e $BASE/states/c$w/$name/done ] || return 1
    done
  done
}

# 1. the cells: the same pairs of brackets, so one memory of a text serves both
python3 -c 'import sys, torch
a, b = ([tuple(p) for p in torch.load(f, weights_only=True, map_location="cpu")["pairs"]] for f in sys.argv[1:3])
assert a == b, (a, b)' "$(keep_of 128)" "$(keep_of 64)" || { echo "the two cells do not share their pairs"; exit 1; }

# 2. the tables of the library and the states of the two cells on the two texts
build() {  # build ORDER...: the tables of the library for the texts of $ALSO
  grep -q "library133 done\|library133 stopped" $BLOGS/tables-$1.log 2>/dev/null && return 0
  OMP_NUM_THREADS=1 python3 $R/stage153/tables153.py --also $ALSO -- --enwik8 "$E8" --enwik9 "$E9" \
    --out $BASE/tables --orders "$@" > $BLOGS/tables-$1.log 2>&1
}
tables() {  # all the orders, in data/tables; three builders side by side when the memory lets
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
  say "the tables of the library: $(cat $BASE/tables/size-00900/bytes.txt) bytes of enwik9 counted," \
    "$(du -sm $BASE/tables | cut -f1) MB"
}
states() {  # states NAME: the states of the two cells on a text (one memory of the text for both)
  local name=$1 text w need=0
  text=$(text_of $name)
  for w in $WIDTHS; do
    [ -e $BASE/states/c$w/$name/done ] || need=1
  done
  [ $need = 0 ] && return 0
  OMP_NUM_THREADS=4 python3 $R/stage139/prepare139.py --text $text --enwik8 "$E8" --source "$MEM" \
    --pairs-from "$(keep_of 128)" --cache $BASE/cache-$name > $BLOGS/prepare-$name.log 2>&1 \
    || { echo "prepare139.py failed: $BLOGS/prepare-$name.log"; return 1; }
  for w in $WIDTHS; do
    [ -e $BASE/states/c$w/$name/done ] && continue
    OMP_NUM_THREADS=4 python3 $R/stage144/states144.py --keep "$(keep_of $w)" --out $BASE/states/c$w/$name \
      --text $text --cache $BASE/cache-$name --foreign $BASE/tables/size-00900 --split test \
      > $BLOGS/states-c$w-$name.log 2>&1
    [ -e $BASE/states/c$w/$name/done ] || { echo "states144.py failed: $BLOGS/states-c$w-$name.log"; return 1; }
    say "dm-$w, $name: $(grep STATES144 $BLOGS/states-c$w-$name.log | sed 's/.*STATES144 //' | cut -c1-110)"
  done
  gone $BASE/cache-$name /data/cache-o1 /data/cache-o2 || return 1
}
collect() {  # collect WIDTH NAME: what a reader takes of a text, with no pointer
  local w=$1 name=$2
  grep -q "FREE186 collect " $BLOGS/collect-c$w-$name.log 2>/dev/null && [ -s $BASE/cache/c$w/$name.npz ] && return 0
  OMP_NUM_THREADS=1 python3 $R/stage186/free186.py collect --prefix --relative --counts $COUNTS \
    --states $BASE/states/c$w/$name --probes "$(probes_of $name)" --out $BASE/cache/c$w/$name.npz \
    > $BLOGS/collect-c$w-$name.log 2>&1
  grep -q "FREE186 collect " $BLOGS/collect-c$w-$name.log && [ -s $BASE/cache/c$w/$name.npz ]
}
if ! kept_all; then
  # the disk: the memory of one text 2.6 GB, the tables under 1 GB, the states of the two cells about 1 GB a text
  [ "$(disk_mb)" -ge "${MX_DISK:-7000}" ] || [ -e $BASE/tables/done ] \
    || { echo "only $(disk_mb) MB of disk for the tables and the states"; exit 1; }
  ALSO=""
  for name in $TEXTS; do
    ALSO="$ALSO $(text_of $name)"
  done
  t0=$(date +%s)
  tables || exit 1
  t1=$(date +%s)
  for name in $TEXTS; do
    states $name || exit 1
  done
  gone $BASE/tables /stage204/data/tables || exit 1
  say "the two cells have read the two texts: the tables took $(( (t1 - t0) / 60 )) minutes, the reading" \
    "$(( ($(date +%s) - t1) / 60 )) minutes; the states take $(du -sm $BASE/states | cut -f1) MB"
  for w in $WIDTHS; do
    mkdir -p $BASE/cache/c$w
    collect $w o1 &
    c1=$!
    collect $w o2 &
    c2=$!
    wait $c1 $c2 || true
  done
  kept_all || { echo "what a reader takes is not kept: $BLOGS/collect-*.log"; exit 1; }
fi
for w in $WIDTHS; do
  for name in $TEXTS; do
    say "dm-$w: $(grep "FREE186 collect " $BLOGS/collect-c$w-$name.log | sed 's/.*FREE186 collect //' | cut -c1-150)"
  done
done

# 3. the readers of stage 186 answer the questions of the five sets, as they are
answer() {  # answer WIDTH TEXT
  grep -q "SPAN177 c$1.pt reads " $LOGS/read-c$1-$2.log 2>/dev/null && [ -s $DATA/answers/c$1.$2.jsonl ] && return 0
  OMP_NUM_THREADS=1 python3 $R/stage177/span177.py read --span $NARROW/heads/c$1.pt --counts $COUNTS \
    --states $BASE/states/c$1/$2 --cache $BASE/cache/c$1/$2.npz --device cpu --out $DATA/answers/c$1.$2.jsonl \
    $PART > $LOGS/read-c$1-$2.log 2>&1
  grep -q "SPAN177 c$1.pt reads " $LOGS/read-c$1-$2.log && [ -s $DATA/answers/c$1.$2.jsonl ]
}
answer 128 o1 &
a1=$!
answer 128 o2 &
a2=$!
answer 64 o1 &
a3=$!
answer 64 o2 &
a4=$!
wait $a1 $a2 $a3 $a4 || true
for w in $WIDTHS; do
  for text in $TEXTS; do
    grep -q "SPAN177 c$w.pt reads " $LOGS/read-c$w-$text.log && [ -s $DATA/answers/c$w.$text.jsonl ] \
      || { echo "the reading failed: $LOGS/read-c$w-$text.log"; exit 1; }
    say "dm-$w: $(grep "SPAN177 c$w.pt reads " $LOGS/read-c$w-$text.log | sed 's/.* reads /reads /' | cut -c1-200)"
  done
done

python3 decide204.py --answers $DATA/answers --narrow $NARROW/answers --wide $WIDE --logs $BLOGS \
  --wide-logs $R/stage203/logs --probes $OTHER/other-probes-1.jsonl $OTHER/other-probes-2.jsonl \
  --gold-other $OTHER/gold.json --gold $GOLD $TRIAL > $LOGS/decision.txt 2> $LOGS/decision.err \
  || { echo "decide204.py failed: $LOGS/decision.err"; cat $LOGS/decision.txt; exit 1; }
cat $LOGS/decision.txt
if [ "${MX_SMALL:-0}" = 1 ]; then
  say "run204 small done: the readers of stage 186 have read the dev parts only"
  exit 0
fi
# the run ended well: the states are removed (they are made again in under an hour)
gone $BASE/states /stage204/data/states || exit 1
say "run204 done"
