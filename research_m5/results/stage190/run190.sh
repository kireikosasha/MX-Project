#!/bin/bash
# Stage 190: the check of the short reading (short190.py, quick190.sh) against the long one.
#
#   1. the eight made-up pages of colab/pages_189.json, the library of 90 MB: quick190.sh (the first run also counts
#      the followers of the memory of enwik8), then stage189/own189.sh; the kept states of the cell and the answers
#      of the two are compared (same190.py);
#   2. the same pages in the other order, a new file: quick190.sh once more -- what a batch of pages costs when
#      everything that is counted once is there;
#   3. the head of alone8 (the first 312 500 bytes of its pages: 259 questions, all of the half for choosing), the
#      library of 900 MB: the short reading, the reader blind; its answers against those stage 177 kept from the
#      long reading of the whole text;
#   4. decide190.py: the rules C and T of README.
#
#   MX_ENWIK8, MX_ENWIK9, MX_MEMORY   as everywhere;  MX_DISK  the megabytes the run asks free (default 5500)
E8=${MX_ENWIK8:?the path of enwik8}
E9=${MX_ENWIK9:?the path of enwik9}
MEM=${MX_MEMORY:?the memory of enwik8}
E8=$(readlink -f "$E8"); E9=$(readlink -f "$E9"); MEM=$(readlink -f "$MEM")
cd "$(dirname "$0")" || exit 1
R=..
M5=../..
D=data
L=logs
KEEP=$M5/colab/cells/enwik8__rotate124-foreign-s256-depth2-dm-256-e33.keep
READER=$M5/colab/readers/blind.pt
PAGES=$M5/colab/pages_189.json
ALONE=$R/stage162/data/alone8
PROBES=$R/stage162/data/alone-probes.jsonl
BEFORE=$R/stage177/data/answers/blind.alone.jsonl
WANT=b1ecf8451d5c5493945f411c2b8d2f592d495ce5a96ec5100ba4c1abc7165275
CORES=4
say() { echo "$(date -u +%H:%M:%S) $*"; }
mkdir -p $D $L $D/work || exit 1
WORK=$(readlink -f $D/work)
for f in "$E8" "$E9" "$MEM/meta.json" $KEEP $READER $PAGES $ALONE $PROBES $BEFORE; do
  [ -s "$f" ] || { echo "$f is not there"; exit 1; }
done
grep -q "FREE186 agree: the same answer at" $R/stage186/logs/check-agree.log 2>/dev/null \
  || { echo "the check of stage 186 (the collect without pointers) has not passed"; exit 1; }
[ "$(sha256sum $ALONE | cut -c1-64)" = $WANT ] || { echo "alone8 is not the text of stage 162"; exit 1; }
free=$(df -BM --output=avail $D | tail -1 | tr -dc 0-9)
[ "$free" -ge "${MX_DISK:-5500}" ] || { echo "the disk has $free MB free, the run asks for ${MX_DISK:-5500}"; exit 1; }
export MX_ENWIK8=$E8 MX_ENWIK9=$E9 MX_MEMORY=$MEM MX_WORK=$WORK MX_LIBRARY=90 MX_CORES=$CORES
unset MX_KEEP MX_READER MX_SHORT MX_TOPS

# 1. the short reading first, then the long one
t=$(date +%s)
MX_PAGES=$PAGES bash quick190.sh > $L/short.out 2>&1 || { echo "quick190.sh failed: $L/short.out"; tail -n 5 $L/short.out; exit 1; }
FIRST=$(( $(date +%s) - t ))
say "the short reading of the pages: $FIRST s ($(grep "^QUICK190 seconds" $L/short.out | cut -c1-200))"
t=$(date +%s)
MX_PAGES=$PAGES bash $R/stage189/own189.sh > $L/long.out 2>&1 || { echo "own189.sh failed: $L/long.out"; tail -n 5 $L/long.out; exit 1; }
LONG=$(( $(date +%s) - t ))
say "the long reading of the pages: $LONG s"
WS=$(ls -d $WORK/*-90-short | head -n 1)
WL=$(ls -d $WORK/*-90 | head -n 1)
[ -e "$WS/states/done" ] && [ -e "$WL/states/done" ] || { echo "the states of the two readings are not there"; exit 1; }
python3 same190.py states --name pages --long "$WL/states" --short "$WS/states" --out $L/states-pages.json \
  > $L/same-pages.log 2>&1 || { echo "same190.py states failed: $L/same-pages.log"; exit 1; }
python3 same190.py answers --name pages --a "$WL/answers.jsonl" --b "$WS/answers.jsonl" --out $L/answers-pages.json \
  >> $L/same-pages.log 2>&1 || { echo "same190.py answers failed: $L/same-pages.log"; exit 1; }
cat $L/same-pages.log
cp "$WS/answers.txt" $L/answers-short.txt
cp "$WL/answers.txt" $L/answers-long.txt
cp "$WS/own-asked.json" $L/asked-first.json
cp "$WS/answers.jsonl" $L/answers-first.jsonl

# 2. the pages in the other order: a batch when all that is counted once is there
python3 -c 'import json, sys
pages = json.load(open(sys.argv[1]))
json.dump(pages[::-1], open(sys.argv[2], "w"), indent=1)' $PAGES $D/pages-other.json || exit 1
t=$(date +%s)
MX_PAGES=$D/pages-other.json bash quick190.sh > $L/other.out 2>&1 || { echo "quick190.sh failed: $L/other.out"; tail -n 5 $L/other.out; exit 1; }
WARM=$(( $(date +%s) - t ))
say "the short reading of the pages in the other order: $WARM s ($(grep "^QUICK190 seconds" $L/other.out | cut -c1-200))"
grep "^OWN189: " $L/other.out
WO=$(ls -d $WORK/*-90-short | grep -v "^$WS\$" | head -n 1)
cp "$WO/own-asked.json" $L/asked-other.json
cp "$WO/answers.jsonl" $L/answers-other.jsonl

# 3. the head of alone8 with the library of 900 MB
export MX_SHORT=312500 MX_TOPS=$WORK/tops
COUNTS=$WORK/word-counts.npz
T=$D/tables-head
build() {
  grep -q "library133 done" $L/head-tables-$1.log 2>/dev/null && return 0
  OMP_NUM_THREADS=1 python3 short190.py $R/stage153/tables153.py --also $ALONE -- --enwik8 "$E8" --enwik9 "$E9" \
    --out $T --orders "$@" > $L/head-tables-$1.log 2>&1
}
t=$(date +%s)
build 32 24 16 &
p1=$!
build 12 &
p2=$!
build 8 &
p3=$!
wait $p1 $p2 $p3
for g in 32 12 8; do
  grep -q "library133 done" $L/head-tables-$g.log || { echo "the tables of the head failed: $L/head-tables-$g.log"; exit 1; }
done
TABLES=$(( $(date +%s) - t ))
say "the tables of the library of 900 MB for the head of alone8: $TABLES s"
t=$(date +%s)
OMP_NUM_THREADS=$CORES python3 short190.py $R/stage139/prepare139.py --text $ALONE --enwik8 "$E8" --source "$MEM" \
  --pairs-from $KEEP --cache $D/cache-head > $L/head-prepare.log 2>&1 || { echo "prepare139.py failed: $L/head-prepare.log"; exit 1; }
OMP_NUM_THREADS=$CORES python3 short190.py $R/stage144/states144.py --keep $KEEP --out $D/states-head --text $ALONE \
  --cache $D/cache-head --foreign $T/size-00900 --split test > $L/head-states.log 2>&1
[ -e $D/states-head/done ] || { echo "states144.py failed: $L/head-states.log"; exit 1; }
CELL=$(( $(date +%s) - t ))
say "the cell has read the head: $CELL s; $(grep STATES144 $L/head-states.log | sed 's/.*STATES144 //' | cut -c1-120)"
python3 -c 'import json, sys
keep = [line for line in open(sys.argv[1]) if json.loads(line)["at"] < 312500 - 2048]
assert keep and all(json.loads(line)["part"] == "dev" for line in keep), "the head holds a question of the test half"
open(sys.argv[2], "w").writelines(keep)
print("the head of alone8: %d questions, all of the half for choosing" % len(keep))' $PROBES $D/head-probes.jsonl || exit 1
t=$(date +%s)
OMP_NUM_THREADS=1 python3 $R/stage186/free186.py collect --prefix --relative --counts $COUNTS --states $D/states-head \
  --probes $D/head-probes.jsonl --out $D/head.npz > $L/head-collect.log 2>&1 || { echo "collect failed: $L/head-collect.log"; exit 1; }
mkdir -p $D/answers
OMP_NUM_THREADS=$CORES python3 $R/stage177/span177.py read --span $READER --counts $COUNTS --states $D/states-head \
  --cache $D/head.npz --device cpu --out $D/answers/blind.head.jsonl > $L/head-read.log 2>&1 \
  || { echo "the reading failed: $L/head-read.log"; exit 1; }
READ=$(( $(date +%s) - t ))
grep "FREE186 collect " $L/head-collect.log | cut -c1-220
python3 same190.py answers --name head --a $BEFORE --b $D/answers/blind.head.jsonl --out $L/answers-head.json \
  > $L/same-head.log 2>&1 || { echo "same190.py answers failed: $L/same-head.log"; exit 1; }
cat $L/same-head.log

# 4. the rules
echo "{\"first\": $FIRST, \"long\": $LONG, \"warm\": $WARM, \"tables\": $TABLES, \"cell\": $CELL, \"read\": $READ}" > $L/seconds.json
python3 decide190.py --logs $L > $L/decision.txt 2> $L/decide.err || { echo "decide190.py failed: $L/decide.err"; exit 1; }
cat $L/decision.txt
say "run190 done"
