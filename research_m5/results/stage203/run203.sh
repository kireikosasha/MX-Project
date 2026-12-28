#!/bin/bash
# Stage 203: the reader sees words.  The frozen cell reads a school text of SQuAD (shuf8 of stage 164), the questions
# of SQuAD alone under their pages (alone8 of stage 162) and the two texts of stage 188 (the questions of five other
# sets alone under their paragraphs).  The reader of the device (blind of stage 177) gets a vector for every word of
# the page and of the question -- counted from the library with no teaching (stage 201) or taught on a large text
# (GloVe) -- and is taught further on the school text exactly as the reader home of stage 199 was (word203.py tune);
# then blind, home and the two readers with words answer the three texts, and decide203.py reads the rules of
# README.  The steps can be repeated.
#
#   MX_ENWIK8, MX_ENWIK9   the paths of enwik8 and enwik9
#   MX_MEMORY              the memory of the 90 MB of enwik8 (cache-standard of stage 114)
#   MX_SMALL=1             a trial: the tables and the states of the cell are made as in the run and stay for it; the
#                          readers are taught twenty blocks and answer the dev parts only, in data-small and
#                          logs-small; no rule is read
E8=${MX_ENWIK8:?the path of enwik8}
E9=${MX_ENWIK9:?the path of enwik9}
MEM=${MX_MEMORY:?the memory of enwik8}
cd "$(dirname "$0")" || exit 1
R=..
M5=../..
KEEP=$M5/colab/cells/enwik8__rotate124-foreign-s256-depth2-dm-256-e33.keep
COUNTS=$R/stage146/data/word-counts.npz
BLIND=$R/stage177/data/heads/blind.pt
HOME_PT=$R/stage199/data/heads/home.pt
GOLD=$R/stage175/data/gold.json
OTHER=$R/stage188/data
WAS=$R/stage199/data/answers
BASE=data   # what the trial and the run both stand on: the states of the cell, what the reader takes
BLOGS=logs
if [ "${MX_SMALL:-0}" = 1 ]; then
  DATA=data-small; LOGS=logs-small; PART="--part dev"; TRIAL="--trial"; BLOCKS="--blocks 20 --epochs 1"
else
  DATA=data; LOGS=logs; PART=""; TRIAL=""; BLOCKS=""
fi
vectors_of() {  # vectors_of NAME: the vectors of the words a reader gets
  case "$1" in
    counted) echo "$R/stage201/data/vectors/counted-00900.npz";;
    given) echo "$R/trial154/data/glove100.npz";;
  esac
}
for f in "$E8" "$E9" "$MEM/meta.json" "$KEEP" "$COUNTS" "$BLIND" "$HOME_PT" "$GOLD" "$R/stage164/data/shuf8" \
         "$R/stage164/data/shuf-probes.jsonl" "$R/stage162/data/alone8" "$R/stage162/data/alone-probes.jsonl" \
         "$OTHER/other8-1" "$OTHER/other8-2" "$OTHER/other-probes-1.jsonl" "$OTHER/other-probes-2.jsonl" \
         "$OTHER/gold.json" "$WAS/blind.alone.jsonl" "$WAS/blind.o1.jsonl" "$WAS/blind.o2.jsonl" \
         "$WAS/home.alone.jsonl" "$WAS/home.o1.jsonl" "$WAS/home.o2.jsonl" "$R/stage199/logs/tune-home.log" \
         "$(vectors_of counted)" "$(vectors_of given)" "$R/stage186/logs/check-agree.log"; do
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
assert "/stage203/" in path and any(path.endswith(tail) for tail in sys.argv[2:]), path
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
  esac
}
probes_of() {  # probes_of NAME: where the answers stand in the text
  case "$1" in
    shuf) echo "$R/stage164/data/shuf-probes.jsonl";;
    alone) echo "$R/stage162/data/alone-probes.jsonl";;
    o1) echo "$OTHER/other-probes-1.jsonl";;
    o2) echo "$OTHER/other-probes-2.jsonl";;
  esac
}
taught() {  # the two readers of the run are taught: the school text is not read again
  grep -q "WORD203 tune done" logs/tune-counted.log 2>/dev/null && [ -s data/heads/counted.pt ] \
    && grep -q "WORD203 tune done" logs/tune-given.log 2>/dev/null && [ -s data/heads/given.pt ]
}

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
  gone $BASE/cache-$name /data/cache-shuf /data/cache-alone /data/cache-o1 /data/cache-o2 || return 1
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
    # the disk: the memory of one text 2.6 GB, the tables 450 MB a text, the states about 1.3 GB a text
    disk=${MX_DISK:-$(( 2600 + 1750 * n + 300 ))}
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
  gone $BASE/tables /stage203/data/tables || return 1
  for name in "$@"; do
    collect $name || return 1
  done
}

# 1. the cell reads the school text, the questions of SQuAD alone and the two texts of the other sets: one pass
#    over the library for the texts that are not read yet
if taught; then
  reading all alone o1 o2 || exit 1
else
  reading all shuf alone o1 o2 || exit 1
fi

# 2. the reader gets the vectors of the words and goes to the school of home again
tune() {  # tune NAME
  local name=$1 out=$DATA/heads/$1.pt log=$LOGS/tune-$1.log
  grep -q "WORD203 tune done" $log 2>/dev/null && [ -s $out ] && return 0
  OMP_NUM_THREADS=2 python3 word203.py tune --span $BLIND --vectors "$(vectors_of $name)" --counts $COUNTS \
    --school $BASE/states/shuf --school-cache $BASE/cache/shuf.npz --dev $BASE/states/alone \
    --dev-cache $BASE/cache/alone.npz --gold $GOLD $BLOCKS --device cpu --out $out > $log 2>&1
  grep -q "WORD203 tune done" $log && [ -s $out ]
}
tune counted &
p1=$!
tune given &
p2=$!
wait $p1 $p2
for name in counted given; do
  grep -q "WORD203 tune done" $LOGS/tune-$name.log 2>/dev/null && [ -s $DATA/heads/$name.pt ] \
    || { echo "the school failed: $LOGS/tune-$name.log"; exit 1; }
  say "$name: $(grep "WORD203 tune on" $LOGS/tune-$name.log | sed 's/.*gets the vectors of/gets the vectors of/' \
    | cut -c1-400)"
  grep "^epoch " $LOGS/tune-$name.log | cut -c1-300 | while read -r line; do say "$name: $line"; done
done

# 3. the four readers answer: blind and home as they are, the two readers with words
answer() {  # answer NAME TEXT
  local name=$1 text=$2 out=$DATA/answers/$1.$2.jsonl log=$LOGS/read-$1-$2.log
  grep -q "\(SPAN177\|WORD203\) .* reads " $log 2>/dev/null && [ -s $out ] && return 0
  case $name in
    blind|home)
      [ $name = blind ] && head=$BLIND || head=$HOME_PT
      OMP_NUM_THREADS=4 python3 $R/stage177/span177.py read --span $head --counts $COUNTS \
        --states $BASE/states/$text --cache $BASE/cache/$text.npz --device cpu --out $out $PART > $log 2>&1;;
    *)
      OMP_NUM_THREADS=4 python3 word203.py read --span $DATA/heads/$name.pt --vectors "$(vectors_of $name)" \
        --counts $COUNTS --states $BASE/states/$text --cache $BASE/cache/$text.npz --device cpu --out $out $PART \
        > $log 2>&1;;
  esac
  grep -q "\(SPAN177\|WORD203\) .* reads " $log && [ -s $out ]
}
for name in blind home counted given; do
  for text in alone o1 o2; do
    answer $name $text || { echo "the reading failed: $LOGS/read-$name-$text.log"; exit 1; }
    say "$name: $(grep "\(SPAN177\|WORD203\) .* reads " $LOGS/read-$name-$text.log | sed 's/.* reads /reads /' \
      | cut -c1-200)"
  done
done
python3 decide203.py --answers $DATA/answers --logs $LOGS --home-log $R/stage199/logs/tune-home.log \
  --probes $OTHER/other-probes-1.jsonl $OTHER/other-probes-2.jsonl --gold-other $OTHER/gold.json --gold $GOLD \
  --was $WAS $TRIAL > $LOGS/decision.txt 2> $LOGS/decision.err \
  || { echo "decide203.py failed: $LOGS/decision.err"; cat $LOGS/decision.txt; exit 1; }
cat $LOGS/decision.txt
if [ "${MX_SMALL:-0}" = 1 ]; then
  say "run203 small done: the readers with words were taught twenty blocks and have read the dev parts only"
  exit 0
fi
# the run ended well: the states are removed (they are made again in under an hour)
gone $BASE/states /stage203/data/states || exit 1
say "run203 done"
