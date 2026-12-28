#!/bin/bash
# Stage 202: the kind of the thing asked for as a filter of the answers of the reader.  The frozen cell reads the two
# texts of stage 188 again (the questions of five other sets alone under their paragraphs), as in stages 188 and 199;
# rank202.py keeps the first runs the readers blind (stage 177) and mixed (stage 199) give every question;
# decide202.py chooses the answer again among them by the kind of thing the judges of stage 201 said from the
# question alone, and reads the rules of README.  Nothing is taught.  The steps can be repeated.
#
#   MX_ENWIK8, MX_ENWIK9   the paths of enwik8 and enwik9
#   MX_MEMORY              the memory of the 90 MB of enwik8 (cache-standard of stage 114)
#   MX_SMALL=1             a trial: the tables and the states of the cell are made as in the run and stay for it; the
#                          runs of the dev part only are kept, in data-small and logs-small; no rule is read
E8=${MX_ENWIK8:?the path of enwik8}
E9=${MX_ENWIK9:?the path of enwik9}
MEM=${MX_MEMORY:?the memory of enwik8}
cd "$(dirname "$0")" || exit 1
R=..
M5=../..
KEEP=$M5/colab/cells/enwik8__rotate124-foreign-s256-depth2-dm-256-e33.keep
COUNTS=$R/stage146/data/word-counts.npz
BLIND=$R/stage177/data/heads/blind.pt
MIXED=$R/stage199/data/heads/mixed.pt
OTHER=$R/stage188/data
JUDGES=$R/stage201/data/judges
BASE=data   # what the trial and the run both stand on: the states of the cell, what the reader takes
BLOGS=logs
if [ "${MX_SMALL:-0}" = 1 ]; then
  DATA=data-small; LOGS=logs-small; PART="--part dev"; TRIAL="--trial"
else
  DATA=data; LOGS=logs; PART=""; TRIAL=""
fi
for f in "$E8" "$E9" "$MEM/meta.json" "$KEEP" "$COUNTS" "$BLIND" "$MIXED" "$OTHER/other8-1" "$OTHER/other8-2" \
         "$OTHER/other-probes-1.jsonl" "$OTHER/other-probes-2.jsonl" "$OTHER/gold.json" \
         "$OTHER/answers/blind.o1.jsonl" "$OTHER/answers/blind.o2.jsonl" "$R/stage199/data/answers/mixed.o1.jsonl" \
         "$R/stage199/data/answers/mixed.o2.jsonl" "$JUDGES/school.json" "$JUDGES/counted-00900.json" \
         "$R/stage186/logs/check-agree.log"; do
  [ -s "$f" ] || { echo "$f is not there"; exit 1; }
done
grep -q "FREE186 agree: the same answer at" $R/stage186/logs/check-agree.log \
  || { echo "the check of the collect without pointers (stage 186) has not passed"; exit 1; }
mkdir -p $BASE/states $BASE/cache $DATA/runs $LOGS $BLOGS || exit 1
say() { echo "$(date -u +%H:%M:%S) $*"; }
free_gb() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }
disk_mb() { df --output=avail -BM . | tail -1 | tr -dc 0-9; }
gone() {  # gone PATH TAIL...: a folder or a file of this stage is removed, when its path ends as one of the tails
  python3 -c 'import os, shutil, sys
path = os.path.abspath(sys.argv[1])
assert "/stage202/" in path and any(path.endswith(tail) for tail in sys.argv[2:]), path
if os.path.isdir(path):
    shutil.rmtree(path)
elif os.path.exists(path):
    os.remove(path)' "$@"
}
text_of() { echo "$OTHER/other8-${1#o}"; }                  # text_of o1
probes_of() { echo "$OTHER/other-probes-${1#o}.jsonl"; }    # probes_of o1

build() {  # build ORDER...: the tables of the library of the cell for the texts of $ALSO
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
  gone $BASE/cache-$name /data/cache-o1 /data/cache-o2 || return 1
  say "$name: the cell has read it: $(grep STATES144 $BLOGS/states-$name.log | cut -c1-120)"
}
collect() {  # collect NAME: what the reader takes of a text, with no pointer
  local name=$1
  grep -q "FREE186 collect " $BLOGS/collect-$name.log 2>/dev/null && [ -s $BASE/cache/$name.npz ] && return 0
  OMP_NUM_THREADS=2 python3 $R/stage186/free186.py collect --prefix --relative --counts $COUNTS \
    --states $BASE/states/$name --probes "$(probes_of $name)" --out $BASE/cache/$name.npz \
    > $BLOGS/collect-$name.log 2>&1
  grep -q "FREE186 collect " $BLOGS/collect-$name.log && [ -s $BASE/cache/$name.npz ] \
    || { echo "free186.py collect failed: $BLOGS/collect-$name.log"; return 1; }
  say "$(grep "FREE186 collect " $BLOGS/collect-$name.log | cut -c1-200)"
}

# 1. the cell reads the two texts of stage 188 again
ALSO=""
todo=""
for name in o1 o2; do
  [ -e $BASE/states/$name/done ] && continue
  todo="$todo $name"
  ALSO="$ALSO $(text_of $name)"
done
if [ -n "$todo" ]; then
  # the disk: the memory of one text 2.6 GB, the tables 450 MB a text, the states about 1.1 GB a text
  disk=${MX_DISK:-6000}
  [ "$(disk_mb)" -ge "$disk" ] || { echo "only $(disk_mb) MB of disk, the reading asks for $disk"; exit 1; }
  t0=$(date +%s)
  tables || exit 1
  t1=$(date +%s)
  for name in $todo; do
    states $name || exit 1
  done
  say "the cell has read$todo: the tables took $(( (t1 - t0) / 60 )) minutes, the reading" \
    "$(( ($(date +%s) - t1) / 60 )) minutes"
fi
gone $BASE/tables /stage202/data/tables || exit 1
for name in o1 o2; do
  collect $name || exit 1
done

# 2. the first runs of the two readers
rank() {  # rank NAME HEAD TEXT
  local out=$DATA/runs/$1.$3.jsonl log=$LOGS/rank-$1-$3.log
  grep -q "RANK202 " $log 2>/dev/null && [ -s $out ] && return 0
  OMP_NUM_THREADS=4 python3 rank202.py --span $2 --counts $COUNTS --states $BASE/states/$3 \
    --cache $BASE/cache/$3.npz --out $out $PART > $log 2>&1
  grep -q "RANK202 " $log && [ -s $out ]
}
for name in blind mixed; do
  case $name in
    blind) head=$BLIND;;
    *) head=$MIXED;;
  esac
  for text in o1 o2; do
    rank $name $head $text || { echo "the runs failed: $LOGS/rank-$name-$text.log"; exit 1; }
    say "$(grep "RANK202 " $LOGS/rank-$name-$text.log | sed 's/.*RANK202 //' | cut -c1-200)"
  done
done

# 3. the answer is chosen again by the kind of thing; the rules
python3 decide202.py --runs $DATA/runs --judges $JUDGES --probes $OTHER/other-probes-1.jsonl \
  $OTHER/other-probes-2.jsonl --gold $OTHER/gold.json --was $OTHER/answers --was-mixed $R/stage199/data/answers \
  $TRIAL > $LOGS/decision.txt 2> $LOGS/decision.err \
  || { echo "decide202.py failed: $LOGS/decision.err"; cat $LOGS/decision.txt; exit 1; }
cat $LOGS/decision.txt
if [ "${MX_SMALL:-0}" = 1 ]; then
  say "run202 small done: no run of a question of the test part is kept"
  exit 0
fi
# the run ended well: the states are removed (they are made again in about forty minutes); the runs stay
gone $BASE/states /stage202/data/states || exit 1
say "run202 done"
