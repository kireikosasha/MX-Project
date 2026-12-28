#!/bin/bash
# Stage 190: stage189/own189.sh with a short reading.  The same text, the same programs, the same cell and reader;
# short190.py lays the test part of the text out as the pages and a kilobyte after them, in the place of 5 MB, runs
# the cell over it as one stream and keeps the commonest followers of the memory of enwik8 between the runs.  The
# library is asked only for the contexts of the pages, the cell reads only the pages.
#
#   MX_ENWIK8, MX_ENWIK9   the paths of enwik8 and enwik9
#   MX_MEMORY              the memory of the 90 MB of enwik8 (stage133/prepare133.py makes it)
#   MX_PAGES               the JSON file of pages and questions (stage189/text189.py says how it is written)
#   MX_WORK                a folder for the work; every file of pages gets its own folder there
#   MX_LIBRARY             the megabytes of enwik9 the library is counted on: 900 (default) or 90
#   MX_KEEP, MX_READER     the cell and the reader (default: the device of the processor)
#   MX_CORES               the threads (default 2)
#
# The pages of one run take at most 311 000 bytes (the first stream of the long reading); more pages: own189.sh,
# or several files.  The answers are printed and stay in WORK/KEY/answers.txt; a second run only prints them.
E8=${MX_ENWIK8:?the path of enwik8}
E9=${MX_ENWIK9:?the path of enwik9}
MEM=${MX_MEMORY:?the memory of enwik8}
PAGES=${MX_PAGES:?the JSON file of pages and questions}
WORK=${MX_WORK:?a folder for the work}
LIB=${MX_LIBRARY:-900}
CORES=${MX_CORES:-2}
mkdir -p "$WORK" || exit 1
E8=$(readlink -f "$E8"); E9=$(readlink -f "$E9"); MEM=$(readlink -f "$MEM")  # the paths may be given from anywhere
PAGES=$(readlink -f "$PAGES"); WORK=$(readlink -f "$WORK")
KEEP=${MX_KEEP:+$(readlink -f "$MX_KEEP")}
READER=${MX_READER:+$(readlink -f "$MX_READER")}
cd "$(dirname "$0")" || exit 1
R=..
M5=../..
KEEP=${KEEP:-$M5/colab/cells/enwik8__rotate124-foreign-s256-depth2-dm-256-e33.keep}
READER=${READER:-$M5/colab/readers/blind.pt}
case "$LIB" in
  900) SIZES=""; SIZE=size-00900;;
  90) SIZES="--sizes 90 --last 90"; SIZE=size-00090;;
  *) echo "MX_LIBRARY is 900 or 90"; exit 1;;
esac
for f in "$E8" "$E9" "$MEM/meta.json" "$KEEP" "$READER" "$PAGES"; do
  [ -s "$f" ] || { echo "$f is not there"; exit 1; }
done
KEY=$(cat "$PAGES" "$KEEP" "$READER" | sha256sum | cut -c1-12)-$LIB-short
W=$WORK/$KEY
L=$W/logs
COUNTS=$WORK/word-counts.npz
mkdir -p "$L" || exit 1
say() { echo "$(date -u +%H:%M:%S) $*"; }
gone() {  # gone PATH TAIL...: a folder or a file of the work is removed, when its path ends as one of the tails
  python3 -c 'import os, shutil, sys
path = os.path.abspath(sys.argv[1])
assert path.startswith(os.path.abspath(sys.argv[2]) + os.sep) and any(path.endswith(t) for t in sys.argv[3:]), path
if os.path.isdir(path):
    shutil.rmtree(path)
elif os.path.exists(path):
    os.remove(path)' "$1" "$W" "${@:2}"
}

if grep -q "^OWN189: " "$W/answers.txt" 2>/dev/null; then
  cat "$W/answers.txt"
  say "quick190: these pages were answered before: $W/answers.txt"
  exit 0
fi
t0=$(date +%s)

# the text
if ! grep -q "^own8: " "$L/text189.log" 2>/dev/null || ! [ -s "$W/own8" ]; then
  python3 -I $R/stage189/text189.py --pages "$PAGES" --enwik8 "$E8" --out "$W" > "$L/text189.log" 2>&1 \
    || { echo "text189.py failed: $L/text189.log"; tail -n 3 "$L/text189.log"; exit 1; }
fi
say "$(grep "^own8: " "$L/text189.log" | cut -c1-210)"
TAKE=$(sed -n 's/^own8: .*the pages take \([0-9][0-9]*\) bytes of .*/\1/p' "$L/text189.log")
[ -n "$TAKE" ] || { echo "text189.py does not say how many bytes the pages take: $L/text189.log"; exit 1; }
if [ "$TAKE" -gt 311000 ]; then
  echo "the pages take $TAKE bytes; a short reading holds 311000: fewer pages in a file, or stage189/own189.sh"
  exit 2
fi
export MX_SHORT=$((TAKE + 1024))
export MX_TOPS=$WORK/tops
t1=$(date +%s)

# the word counts of the taught part of enwik8
[ -s "$COUNTS" ] || python3 $R/stage146/point146.py counts --enwik8 "$E8" --out "$COUNTS" > "$L/counts.log" 2>&1 \
  || { echo "the word counts failed: $L/counts.log"; exit 1; }
t2=$(date +%s)

# the tables of the library for the contexts of the pages, and the cell reads the pages once
build() {  # build ORDER...
  grep -q "library133 done\|library133 stopped" "$L/tables-$1.log" 2>/dev/null && return 0
  OMP_NUM_THREADS=1 python3 short190.py $R/stage153/tables153.py --also "$W/own8" -- --enwik8 "$E8" --enwik9 "$E9" \
    --out "$W/tables" --orders "$@" $SIZES > "$L/tables-$1.log" 2>&1
}
t3=$t2; t4=$t2; t5=$t2
if ! [ -e "$W/states/done" ]; then
  free=$(df -BM --output=avail "$W" | tail -1 | tr -dc 0-9)
  [ "$free" -ge 1500 ] || { echo "the disk has $free MB free, the short reading asks for 1500"; exit 1; }
  if ! [ -e "$W/tables/done" ]; then
    if [ "$CORES" -ge 3 ]; then
      build 32 24 16 &
      p1=$!
      build 12 &
      p2=$!
      build 8 &
      p3=$!
      wait $p1 $p2 $p3
      GROUPS_OF="32 12 8"
    else
      build 32 24 16 &
      p1=$!
      build 12 8 &
      p2=$!
      wait $p1 $p2
      GROUPS_OF="32 12"
    fi
    for g in $GROUPS_OF; do
      grep -q "library133 done\|library133 stopped" "$L/tables-$g.log" || { echo "the tables failed: $L/tables-$g.log"; exit 1; }
    done
    for k in 8 12 16 24 32; do
      [ -s "$W/tables/$SIZE/order-$k.pair.npy" ] || { echo "no table of order $k in $W/tables/$SIZE"; exit 1; }
    done
    touch "$W/tables/done"
  fi
  t3=$(date +%s)
  say "the tables of the library: $(cat "$W/tables/$SIZE/bytes.txt") bytes of enwik9 counted for the contexts of $MX_SHORT bytes"
  OMP_NUM_THREADS=$CORES python3 short190.py $R/stage139/prepare139.py --text "$W/own8" --enwik8 "$E8" --source "$MEM" \
    --pairs-from "$KEEP" --cache "$W/cache-own" > "$L/prepare.log" 2>&1 \
    || { echo "prepare139.py failed: $L/prepare.log"; exit 1; }
  t4=$(date +%s)
  OMP_NUM_THREADS=$CORES python3 short190.py $R/stage144/states144.py --keep "$KEEP" --out "$W/states" --text "$W/own8" \
    --cache "$W/cache-own" --foreign "$W/tables/$SIZE" --split test > "$L/states.log" 2>&1
  [ -e "$W/states/done" ] || { echo "states144.py failed: $L/states.log"; exit 1; }
  t5=$(date +%s)
  gone "$W/cache-own" /cache-own || exit 1
  gone "$W/tables" /tables || exit 1
  say "the cell has read the pages: $(grep STATES144 "$L/states.log" | sed 's/.*STATES144 //' | cut -c1-120)"
fi

# what the reader takes of the text, and the answers
grep -q "FREE186 collect " "$L/collect.log" 2>/dev/null && [ -s "$W/own.npz" ] || \
  OMP_NUM_THREADS=1 python3 $R/stage186/free186.py collect --prefix --relative --counts "$COUNTS" \
    --states "$W/states" --probes "$W/own-probes.jsonl" --out "$W/own.npz" > "$L/collect.log" 2>&1
grep -q "FREE186 collect " "$L/collect.log" && [ -s "$W/own.npz" ] \
  || { echo "free186.py collect failed: $L/collect.log"; exit 1; }
grep -q "SPAN177 .* reads " "$L/read.log" 2>/dev/null && [ -s "$W/answers.jsonl" ] || \
  OMP_NUM_THREADS=$CORES python3 $R/stage177/span177.py read --span "$READER" --counts "$COUNTS" \
    --states "$W/states" --cache "$W/own.npz" --device cpu --out "$W/answers.jsonl" > "$L/read.log" 2>&1
grep -q "SPAN177 .* reads " "$L/read.log" && [ -s "$W/answers.jsonl" ] \
  || { echo "the reading failed: $L/read.log"; exit 1; }
python3 $R/stage189/show189.py --asked "$W/own-asked.json" --answers "$W/answers.jsonl" > "$W/answers.txt.new" \
  2> "$L/show.err" || { echo "show189.py failed: $L/show.err"; exit 1; }
mv "$W/answers.txt.new" "$W/answers.txt"
t6=$(date +%s)
cat "$W/answers.txt"
echo "QUICK190 seconds: the text $((t1 - t0)), the word counts $((t2 - t1)), the tables of the library $((t3 - t2))," \
  "the memory of enwik8 $((t4 - t3)), the cell $((t5 - t4)), the reader $((t6 - t5)); in all $((t6 - t0))" | tee "$L/seconds.txt"
say "quick190 done: $W/answers.txt"
