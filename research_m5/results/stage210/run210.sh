#!/bin/bash
# Stage 210: a skill is a file.  The reader of the device (blind of stage 177) was taught on the questions of SQuAD
# only; a school of several sets teaches it the sets it holds (stage 199).  Here the reader is taught further on
# the first K questions of ONE other set and of nothing else -- NaturalQuestionsShort (more8-1 of stage 199) and
# HotpotQA (more8-2), K = 16, 64, 256, 1024 and all the questions of the school text -- tune210.py: ten readers of
# one kind, every one a file.  The frozen cell reads the two school texts and the questions of SQuAD alone under
# their pages (alone8), then the two texts of stage 188; the readers answer (span177.py read), and decide210.py
# reads the rules of README: how many questions a kind needs, a reader of one kind against the one reader of the
# school of several sets (mixed of stage 199), and the device that holds three readers and gives the answer of the
# one that is the most sure.  The steps can be repeated.
#
#   MX_ENWIK8, MX_ENWIK9   the paths of enwik8 and enwik9
#   MX_MEMORY              the memory of the 90 MB of enwik8 (cache-standard of stage 114)
#   MX_TRAIN               the folder with the training sets of MRQA (NAME.jsonl.gz)
#   MX_SETS                the folder with the development sets of MRQA stage 188 reads
#   MX_SMALL=1             a trial: the texts, the tables, the states of the schools and of alone8 are made as in the
#                          run and stay for it; two readers of every kind (16 and 64 questions) are taught two steps
#                          and answer the dev half of alone8 only, in data-small and logs-small; the texts of stage
#                          188 are not read; no rule
#   MX_STEPS=N             a check of this script only: every reader is taught N steps
E8=${MX_ENWIK8:?the path of enwik8}
E9=${MX_ENWIK9:?the path of enwik9}
MEM=${MX_MEMORY:?the memory of enwik8}
TRAIN=${MX_TRAIN:?the folder with the training sets of MRQA}
SETS=${MX_SETS:?the folder with the development sets of MRQA}
cd "$(dirname "$0")" || exit 1
R=${MX_RESULTS:-..}
M5=$R/..
KEEP=$M5/colab/cells/enwik8__rotate124-foreign-s256-depth2-dm-256-e33.keep
COUNTS=$R/stage146/data/word-counts.npz
BLIND=$R/stage177/data/heads/blind.pt
GOLD=$R/stage175/data/gold.json
OTHER=$R/stage188/data
MIXED=$R/stage199/data/answers
BASE=data   # what the trial and the run both stand on: the texts, the states of the cell, what the reader takes
BLOGS=logs
if [ "${MX_SMALL:-0}" = 1 ]; then
  DATA=data-small; LOGS=logs-small; PART="--part dev"; TRIAL="--trial"; SIZES="16 64"; STEPS="--steps 2 --epochs 1"
else
  DATA=data; LOGS=logs; PART=""; TRIAL=""; SIZES="16 64 256 1024 all"; STEPS=""
fi
[ -z "${MX_STEPS:-}" ] || STEPS="--steps $MX_STEPS --epochs 1"
# the two school texts, as they are named in README of stage 199
WANT="7d17996d31d63cec13e412c9e638a74a440b1dc4d031a21d7a4795a8f28447bc
ee0cdcee59d6f87fcb3cd11a442d0ce201294ef3b35749d37f2697ab6879c154"
for f in "$E8" "$E9" "$MEM/meta.json" "$KEEP" "$COUNTS" "$BLIND" "$GOLD" "$R/stage162/data/alone8" \
         "$R/stage162/data/alone-probes.jsonl" "$OTHER/other8-1" "$OTHER/other8-2" "$OTHER/other-probes-1.jsonl" \
         "$OTHER/other-probes-2.jsonl" "$OTHER/gold.json" "$OTHER/answers/blind.o1.jsonl" \
         "$OTHER/answers/blind.o2.jsonl" "$R/stage177/data/answers/blind.alone.jsonl" \
         "$R/stage186/logs/check-agree.log" "$R/stage199/text199.py" "$MIXED/mixed.alone.jsonl" \
         "$MIXED/mixed.o1.jsonl" "$MIXED/mixed.o2.jsonl"; do
  [ -s "$f" ] || { echo "$f is not there"; exit 1; }
done
grep -q "FREE186 agree: the same answer at" $R/stage186/logs/check-agree.log \
  || { echo "the check of the collect without pointers (stage 186) has not passed"; exit 1; }
mkdir -p $BASE/states $BASE/cache $DATA/answers $DATA/heads $LOGS $BLOGS || exit 1
say() { echo "$(date -u +%H:%M:%S) $*"; }
free_gb() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }
disk_mb() { df --output=avail -BM . | tail -1 | tr -dc 0-9; }
gone() {  # gone PATH TAIL...: a folder or a file of this stage is removed, when its path ends as one of the tails
  python3 -c 'import os, shutil, sys
path = os.path.abspath(sys.argv[1])
assert "/stage210/" in path and any(path.endswith(tail) for tail in sys.argv[2:]), path
if os.path.isdir(path):
    shutil.rmtree(path)
elif os.path.exists(path):
    os.remove(path)' "$@"
}
text_of() {  # text_of NAME: the text
  case "$1" in
    alone) echo "$R/stage162/data/alone8";;
    o1) echo "$OTHER/other8-1";;
    o2) echo "$OTHER/other8-2";;
    *) echo "$BASE/more8-${1#more-}";;
  esac
}
probes_of() {  # probes_of NAME: where the answers stand in the text
  case "$1" in
    alone) echo "$R/stage162/data/alone-probes.jsonl";;
    o1) echo "$OTHER/other-probes-1.jsonl";;
    o2) echo "$OTHER/other-probes-2.jsonl";;
    *) echo "$BASE/more-probes-${1#more-}.jsonl";;
  esac
}
school_of() {  # school_of KIND: the school text of a kind of questions
  case "$1" in
    nq) echo more-1;;
    hotpot) echo more-2;;
  esac
}
taught() {  # the readers of the run are taught: the school texts are not read again
  local kind size
  for kind in nq hotpot; do
    for size in 16 64 256 1024 all; do
      grep -q "TUNE210 done" logs/tune-$kind-$size.log 2>/dev/null && [ -s data/heads/$kind-$size.pt ] || return 1
    done
  done
}

# 1. the school texts of the two other sets (text199.py makes three; the third is not read here)
texts_there() {
  local k
  grep -q "TEXT199 done" $BLOGS/text199.log 2>/dev/null || return 1
  for k in 1 2; do [ -s $BASE/more8-$k ] && [ -s $BASE/more-probes-$k.jsonl ] || return 1; done
}
if ! taught && ! texts_there; then
  OMP_NUM_THREADS=1 python3 -I $R/stage199/text199.py --train "$TRAIN" --dev "$SETS" --enwik8 "$E8" --out $BASE \
    > $BLOGS/text199.log 2>&1
  texts_there || { echo "text199.py failed: $BLOGS/text199.log"; exit 1; }
  gone $BASE/more8-3 /data/more8-3 || exit 1
  grep "^more8-[12]\|^the test of stage 188" $BLOGS/text199.log | cut -c1-330 | while read -r line; do
    say "$line"
  done
fi
if ! taught; then  # the school texts named in README, byte for byte
  k=0
  for want in $WANT; do
    k=$((k + 1))
    [ "$(sha256sum $BASE/more8-$k | cut -d" " -f1)" = "$want" ] \
      || { echo "more8-$k is not the text named in README"; exit 1; }
  done
  say "the school texts are the texts named in README: $(grep -c "" $BASE/more-probes-1.jsonl) and" \
    "$(grep -c "" $BASE/more-probes-2.jsonl) questions"
fi

build() {  # build TAG ORDER...: the tables of the library of the cell for the texts of $ALSO
  local tag=$1
  shift
  grep -q "library133 done\|library133 stopped" $BLOGS/tables-$tag-$1.log 2>/dev/null && return 0
  OMP_NUM_THREADS=1 python3 $R/stage153/tables153.py --also $ALSO -- --enwik8 "$E8" --enwik9 "$E9" \
    --out $BASE/tables --orders "$@" > $BLOGS/tables-$tag-$1.log 2>&1
}
tables() {  # tables TAG: all the orders; three builders side by side when the memory lets
  local tag=$1 g k p1 p2 p3
  [ -e $BASE/tables/done ] && return 0
  if [ "$(free_gb)" -ge 12 ]; then
    build $tag 32 24 16 &
    p1=$!
    build $tag 12 &
    p2=$!
    build $tag 8 &
    p3=$!
    wait $p1 $p2 $p3
  fi
  # what is not built yet (the memory was short, or a builder fell) is built alone
  build $tag 32 24 16
  build $tag 12
  build $tag 8
  for g in 32 12 8; do
    grep -q "library133 done\|library133 stopped" $BLOGS/tables-$tag-$g.log \
      || { echo "the tables failed: $BLOGS/tables-$tag-$g.log"; return 1; }
  done
  for k in 8 12 16 24 32; do
    [ -s $BASE/tables/size-00900/order-$k.pair.npy ] || { echo "no table of order $k in $BASE/tables"; return 1; }
  done
  touch $BASE/tables/done
  say "the tables of the cell ($tag): $(cat $BASE/tables/size-00900/bytes.txt) bytes of enwik9 counted," \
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
  gone $BASE/cache-$name /data/cache-alone /data/cache-o1 /data/cache-o2 /data/cache-more-1 /data/cache-more-2 \
    || return 1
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
reading() {  # reading TAG NAME...: the tables for the texts, the cell reads them, the tables are removed
  local tag=$1 name todo="" n=0 disk t0 t1
  shift
  ALSO=""
  for name in "$@"; do
    [ -e $BASE/states/$name/done ] && continue
    [ -s "$(text_of $name)" ] || { echo "$(text_of $name) is not there"; return 1; }
    todo="$todo $name"
    ALSO="$ALSO $(text_of $name)"
    n=$((n + 1))
  done
  if [ -n "$todo" ]; then
    # the disk: the memory of one text 2.6 GB, the tables 450 MB a text, the states about 1.1 GB a text
    disk=${MX_DISK:-$(( 2600 + 1550 * n + 300 ))}
    [ "$(disk_mb)" -ge "$disk" ] \
      || { echo "only $(disk_mb) MB of disk, the reading ($tag) asks for $disk"; return 1; }
    t0=$(date +%s)
    tables $tag || return 1
    t1=$(date +%s)
    for name in $todo; do
      states $name || return 1
    done
    say "the cell has read$todo: the tables took $(( (t1 - t0) / 60 )) minutes, the reading" \
      "$(( ($(date +%s) - t1) / 60 )) minutes"
  fi
  gone $BASE/tables /stage210/data/tables || return 1
  for name in "$@"; do
    collect $name || return 1
  done
}

# 2. the cell reads the two school texts and the questions of SQuAD alone under their pages
if taught; then
  reading home alone || exit 1
else
  reading school more-1 more-2 alone || exit 1
fi

# 3. the readers of one kind: the reader as it is goes to school on the first K questions of one set
tune() {  # tune KIND SIZE
  local name=$1-$2 out=$DATA/heads/$1-$2.pt log=$LOGS/tune-$1-$2.log s take=""
  grep -q "TUNE210 done" $log 2>/dev/null && [ -s $out ] && return 0
  s=$(school_of $1)
  [ "$2" = all ] || take="--take $2"
  OMP_NUM_THREADS=2 python3 tune210.py --span $BLIND --counts $COUNTS --school $BASE/states/$s \
    --school-cache $BASE/cache/$s.npz --dev $BASE/states/alone --dev-cache $BASE/cache/alone.npz --gold $GOLD \
    $take $STEPS --device cpu --out $out > $log 2>&1
  grep -q "TUNE210 done" $log && [ -s $out ] || { echo "the school failed: $log"; return 1; }
}
kind() {  # kind KIND: its readers, one after another
  local size
  for size in $SIZES; do
    tune $1 $size || return 1
  done
}
kind nq &
p1=$!
kind hotpot &
p2=$!
wait $p1 $p2
for k in nq hotpot; do
  for size in $SIZES; do
    grep -q "TUNE210 done" $LOGS/tune-$k-$size.log 2>/dev/null && [ -s $DATA/heads/$k-$size.pt ] \
      || { echo "the school failed: $LOGS/tune-$k-$size.log"; exit 1; }
    say "$k-$size: $(grep "TUNE210 on" $LOGS/tune-$k-$size.log | sed 's/.*is taught further on/taught further on/' \
      | sed 's/; the [0-9]* answers of the dev half.*//' | cut -c1-330)"
    grep "^epoch \|^TUNE210 done" $LOGS/tune-$k-$size.log | tail -n 2 | cut -c1-260 | while read -r line; do
      say "$k-$size: $line"
    done
  done
done

# 4. the cell reads the two texts of stage 188 again (the run only; the school texts leave the disk first)
if [ "${MX_SMALL:-0}" = 1 ]; then
  READS="alone"
else
  for name in more-1 more-2; do
    gone $BASE/states/$name /data/states/more-1 /data/states/more-2 || exit 1
  done
  reading other o1 o2 || exit 1
  READS="alone o1 o2"
fi

# 5. the readers answer: blind and the two readers of all the questions read every text, a reader of fewer
# questions reads the text of its own set
answer() {  # answer NAME HEAD TEXT
  local out=$DATA/answers/$1.$3.jsonl log=$LOGS/read-$1-$3.log
  grep -q "SPAN177 .* reads " $log 2>/dev/null && [ -s $out ] && return 0
  OMP_NUM_THREADS=4 python3 $R/stage177/span177.py read --span $2 --counts $COUNTS --states $BASE/states/$3 \
    --cache $BASE/cache/$3.npz --device cpu --out $out $PART > $log 2>&1
  grep -q "SPAN177 .* reads " $log && [ -s $out ] || { echo "the reading failed: $log"; return 1; }
  say "$1: $(grep "SPAN177 .* reads " $log | sed 's/.* reads /reads /' | cut -c1-200)"
}
for text in $READS; do
  answer blind $BLIND $text || exit 1
done
for k in nq hotpot; do
  case $k in
    nq) own=o1;;
    hotpot) own=o2;;
  esac
  for size in $SIZES; do
    if [ "${MX_SMALL:-0}" = 1 ] || [ $size = all ]; then
      for text in $READS; do
        answer $k-$size $DATA/heads/$k-$size.pt $text || exit 1
      done
    else
      answer $k-$size $DATA/heads/$k-$size.pt $own || exit 1
    fi
  done
done
python3 decide210.py --answers $DATA/answers --logs $LOGS --probes $OTHER/other-probes-1.jsonl \
  $OTHER/other-probes-2.jsonl --gold-other $OTHER/gold.json --gold $GOLD --was $OTHER/answers \
  --was-alone $R/stage177/data/answers/blind.alone.jsonl --mixed $MIXED $TRIAL \
  > $LOGS/decision.txt 2> $LOGS/decision.err \
  || { echo "decide210.py failed: $LOGS/decision.err"; cat $LOGS/decision.txt; tail -n 5 $LOGS/decision.err; exit 1; }
cat $LOGS/decision.txt
if [ "${MX_SMALL:-0}" = 1 ]; then
  say "run210 small done: the readers of one kind have read no question of the five other sets"
  exit 0
fi
# the run ended well: the school texts and the states are removed (they are made again in about an hour)
for k in 1 2; do
  gone $BASE/more8-$k /data/more8-1 /data/more8-2 || exit 1
done
gone $BASE/states /stage210/data/states || exit 1
say "run210 done"
