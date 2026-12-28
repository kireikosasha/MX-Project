#!/bin/bash
# Stage 199: a school of several sets.  The reader of the device (blind of stage 177) was taught on the questions of
# SQuAD only and reads the questions of other people by half (stage 188).  text199.py puts questions of the training
# files of three other sets of MRQA (NaturalQuestionsShort, HotpotQA, NewsQA) alone under their paragraphs into
# three texts; the frozen cell reads them, a school text of SQuAD (shuf8 of stage 164) and the questions of SQuAD
# alone under their pages (alone8 of stage 162); the reader is taught further from the weights it has, on the four
# school texts (mixed) and on the school text of SQuAD alone (home, the control) -- tune199.py; then the cell reads
# the two texts of stage 188 again, and the three readers answer them and alone8 (span177.py read); decide199.py
# reads the rules of README.  The steps can be repeated.
#
#   MX_ENWIK8, MX_ENWIK9   the paths of enwik8 and enwik9
#   MX_MEMORY              the memory of the 90 MB of enwik8 (cache-standard of stage 114)
#   MX_TRAIN               the folder with the training sets of MRQA (NAME.jsonl.gz)
#   MX_SETS                the folder with the development sets of MRQA stage 188 reads
#   MX_SMALL=1             a trial: the texts, the tables, the states of the schools and of alone8 are made as in the
#                          run and stay for it; the readers are taught twenty blocks and answer the dev half of
#                          alone8 only, in data-small and logs-small; the texts of stage 188 are not read; no rule
E8=${MX_ENWIK8:?the path of enwik8}
E9=${MX_ENWIK9:?the path of enwik9}
MEM=${MX_MEMORY:?the memory of enwik8}
TRAIN=${MX_TRAIN:?the folder with the training sets of MRQA}
SETS=${MX_SETS:?the folder with the development sets of MRQA}
cd "$(dirname "$0")" || exit 1
R=..
M5=../..
KEEP=$M5/colab/cells/enwik8__rotate124-foreign-s256-depth2-dm-256-e33.keep
COUNTS=$R/stage146/data/word-counts.npz
BLIND=$R/stage177/data/heads/blind.pt
GOLD=$R/stage175/data/gold.json
OTHER=$R/stage188/data
BASE=data   # what the trial and the run both stand on: the texts, the states of the cell, what the reader takes
BLOGS=logs
if [ "${MX_SMALL:-0}" = 1 ]; then
  DATA=data-small; LOGS=logs-small; PART="--part dev"; TRIAL="--trial"; BLOCKS="--blocks 20 --epochs 1"
else
  DATA=data; LOGS=logs; PART=""; TRIAL=""; BLOCKS=""
fi
SCHOOLS="shuf more-1 more-2 more-3"
# the three school texts named in README
WANT="7d17996d31d63cec13e412c9e638a74a440b1dc4d031a21d7a4795a8f28447bc
ee0cdcee59d6f87fcb3cd11a442d0ce201294ef3b35749d37f2697ab6879c154
1a2bbc666a413d1d72c58bedbf542da573ce2388418f98539d26d32513ca4478"
for f in "$E8" "$E9" "$MEM/meta.json" "$KEEP" "$COUNTS" "$BLIND" "$GOLD" "$R/stage164/data/shuf8" \
         "$R/stage164/data/shuf-probes.jsonl" "$R/stage162/data/alone8" "$R/stage162/data/alone-probes.jsonl" \
         "$OTHER/other8-1" "$OTHER/other8-2" "$OTHER/other-probes-1.jsonl" "$OTHER/other-probes-2.jsonl" \
         "$OTHER/gold.json" "$OTHER/answers/blind.o1.jsonl" "$OTHER/answers/blind.o2.jsonl" \
         "$R/stage177/data/answers/blind.alone.jsonl" "$R/stage186/logs/check-agree.log"; do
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
assert "/stage199/" in path and any(path.endswith(tail) for tail in sys.argv[2:]), path
if os.path.isdir(path):
    shutil.rmtree(path)
elif os.path.exists(path):
    os.remove(path)' "$@"
}
text_of() {  # text_of NAME: the text
  case "$1" in
    shuf) echo "$R/stage164/data/shuf8";;
    alone) echo "$R/stage162/data/alone8";;
    o1) echo "$OTHER/other8-1";;
    o2) echo "$OTHER/other8-2";;
    *) echo "$BASE/more8-${1#more-}";;
  esac
}
probes_of() {  # probes_of NAME: where the answers stand in the text
  case "$1" in
    shuf) echo "$R/stage164/data/shuf-probes.jsonl";;
    alone) echo "$R/stage162/data/alone-probes.jsonl";;
    o1) echo "$OTHER/other-probes-1.jsonl";;
    o2) echo "$OTHER/other-probes-2.jsonl";;
    *) echo "$BASE/more-probes-${1#more-}.jsonl";;
  esac
}
taught() {  # the two readers of the run are taught: the school texts are not read again
  grep -q "TUNE199 done" logs/tune-mixed.log 2>/dev/null && [ -s data/heads/mixed.pt ] \
    && grep -q "TUNE199 done" logs/tune-home.log 2>/dev/null && [ -s data/heads/home.pt ]
}

# 1. the school texts of the three other sets
texts_there() {
  local k
  grep -q "TEXT199 done" $BLOGS/text199.log 2>/dev/null || return 1
  for k in 1 2 3; do [ -s $BASE/more8-$k ] && [ -s $BASE/more-probes-$k.jsonl ] || return 1; done
}
if ! taught && ! texts_there; then
  OMP_NUM_THREADS=1 python3 -I text199.py --train "$TRAIN" --dev "$SETS" --enwik8 "$E8" --out $BASE \
    > $BLOGS/text199.log 2>&1
  texts_there || { echo "text199.py failed: $BLOGS/text199.log"; exit 1; }
  grep "^more8-\|^the test of stage 188" $BLOGS/text199.log | cut -c1-330 | while read -r line; do say "$line"; done
fi
if ! taught; then  # the school texts named in README, byte for byte
  k=0
  for want in $WANT; do
    k=$((k + 1))
    [ "$(sha256sum $BASE/more8-$k | cut -d" " -f1)" = "$want" ] \
      || { echo "more8-$k is not the text named in README"; exit 1; }
  done
  say "the school texts are the texts named in README: $(grep -c "" $BASE/more-probes-1.jsonl)," \
    "$(grep -c "" $BASE/more-probes-2.jsonl) and $(grep -c "" $BASE/more-probes-3.jsonl) questions"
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
  gone $BASE/cache-$name /data/cache-shuf /data/cache-alone /data/cache-o1 /data/cache-o2 /data/cache-more-1 \
    /data/cache-more-2 /data/cache-more-3 || return 1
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
  gone $BASE/tables /stage199/data/tables || return 1
  for name in "$@"; do
    collect $name || return 1
  done
}

# 2. the cell reads the school texts and the questions of SQuAD alone under their pages
if taught; then
  reading home alone || exit 1
else
  reading school $SCHOOLS alone || exit 1
fi

# 3. the reader goes to school again: on the four school texts, and on the school text of SQuAD alone
tune() {  # tune NAME SCHOOL...
  local name=$1 out=$DATA/heads/$1.pt log=$LOGS/tune-$1.log s schools="" caches=""
  shift
  grep -q "TUNE199 done" $log 2>/dev/null && [ -s $out ] && return 0
  for s in "$@"; do
    schools="$schools $BASE/states/$s"
    caches="$caches $BASE/cache/$s.npz"
  done
  OMP_NUM_THREADS=2 python3 tune199.py --span $BLIND --counts $COUNTS --school $schools --school-cache $caches \
    --dev $BASE/states/alone --dev-cache $BASE/cache/alone.npz --gold $GOLD $BLOCKS --device cpu --out $out \
    > $log 2>&1
  grep -q "TUNE199 done" $log && [ -s $out ]
}
tune mixed $SCHOOLS &
p1=$!
tune home shuf &
p2=$!
wait $p1 $p2
for name in mixed home; do
  grep -q "TUNE199 done" $LOGS/tune-$name.log 2>/dev/null && [ -s $DATA/heads/$name.pt ] \
    || { echo "the school failed: $LOGS/tune-$name.log"; exit 1; }
  say "$name: $(grep "TUNE199 on" $LOGS/tune-$name.log | sed 's/.*is taught further on/taught further on/' \
    | cut -c1-330)"
  grep "^epoch " $LOGS/tune-$name.log | cut -c1-260 | while read -r line; do say "$name: $line"; done
done

# 4. the cell reads the two texts of stage 188 again (the run only; the school texts leave the disk first)
if [ "${MX_SMALL:-0}" = 1 ]; then
  READS="alone"
else
  for name in $SCHOOLS; do
    gone $BASE/states/$name /data/states/shuf /data/states/more-1 /data/states/more-2 /data/states/more-3 || exit 1
  done
  reading other o1 o2 || exit 1
  READS="alone o1 o2"
fi

# 5. the three readers answer
answer() {  # answer NAME HEAD TEXT
  local out=$DATA/answers/$1.$3.jsonl log=$LOGS/read-$1-$3.log
  grep -q "SPAN177 .* reads " $log 2>/dev/null && [ -s $out ] && return 0
  OMP_NUM_THREADS=4 python3 $R/stage177/span177.py read --span $2 --counts $COUNTS --states $BASE/states/$3 \
    --cache $BASE/cache/$3.npz --device cpu --out $out $PART > $log 2>&1
  grep -q "SPAN177 .* reads " $log && [ -s $out ]
}
for name in blind mixed home; do
  case $name in
    blind) head=$BLIND;;
    *) head=$DATA/heads/$name.pt;;
  esac
  for text in $READS; do
    answer $name $head $text || { echo "the reading failed: $LOGS/read-$name-$text.log"; exit 1; }
    say "$name: $(grep "SPAN177 .* reads " $LOGS/read-$name-$text.log | sed 's/.* reads /reads /' | cut -c1-200)"
  done
done
python3 decide199.py --answers $DATA/answers --logs $LOGS --probes $OTHER/other-probes-1.jsonl \
  $OTHER/other-probes-2.jsonl --gold-other $OTHER/gold.json --gold $GOLD --was $OTHER/answers \
  --was-alone $R/stage177/data/answers/blind.alone.jsonl $TRIAL > $LOGS/decision.txt 2> $LOGS/decision.err \
  || { echo "decide199.py failed: $LOGS/decision.err"; cat $LOGS/decision.txt; exit 1; }
cat $LOGS/decision.txt
if [ "${MX_SMALL:-0}" = 1 ]; then
  say "run199 small done: the readers taught further have read no question of the five other sets"
  exit 0
fi
# the run ended well: the school texts and the states are removed (they are made again in about an hour)
for k in 1 2 3; do
  gone $BASE/more8-$k /data/more8-1 /data/more8-2 /data/more8-3 || exit 1
done
gone $BASE/states /stage199/data/states || exit 1
say "run199 done"
