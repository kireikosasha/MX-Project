#!/bin/bash
# Stage 189: the device answers questions on pages of one's own.  The pages and the questions are a JSON file
# (text189.py says how it is written); the frozen cell reads them once, the reader gives a run of words of the page
# for every question.  Nothing is taught: the cell and the reader are the files of the repository.
#
#   MX_ENWIK8, MX_ENWIK9   the paths of enwik8 and enwik9
#   MX_MEMORY              the memory of the 90 MB of enwik8 (stage133/prepare133.py makes it)
#   MX_PAGES               the JSON file of pages and questions
#   MX_WORK                a folder for the work; every file of pages gets its own folder there
#   MX_LIBRARY             the megabytes of enwik9 the library is counted on: 900 (default) or 90 (ten times faster)
#   MX_KEEP, MX_READER     the cell and the reader (default: the device of the processor,
#                          colab/cells/...dm-256-e33.keep and colab/readers/blind.pt)
#   MX_CORES               the threads (default 2)
#
# The answers are printed and stay in WORK/KEY/answers.txt; a second run on the same pages only prints them.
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
KEY=$(cat "$PAGES" "$KEEP" "$READER" | sha256sum | cut -c1-12)-$LIB
W=$WORK/$KEY
L=$W/logs
COUNTS=$WORK/word-counts.npz
mkdir -p "$L" || exit 1
say() { echo "$(date -u +%H:%M:%S) $*"; }
free_gb() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }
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
  say "own189: these pages were answered before: $W/answers.txt"
  exit 0
fi

# the text
if ! grep -q "^own8: " "$L/text189.log" 2>/dev/null || ! [ -s "$W/own8" ]; then
  python3 -I text189.py --pages "$PAGES" --enwik8 "$E8" --out "$W" > "$L/text189.log" 2>&1 \
    || { echo "text189.py failed: $L/text189.log"; tail -n 3 "$L/text189.log"; exit 1; }
fi
say "$(grep "^own8: " "$L/text189.log" | cut -c1-210)"

# the word counts of the taught part of enwik8
[ -s "$COUNTS" ] || python3 $R/stage146/point146.py counts --enwik8 "$E8" --out "$COUNTS" > "$L/counts.log" 2>&1 \
  || { echo "the word counts failed: $L/counts.log"; exit 1; }

# the tables of the library, and the cell reads the text once
build() {  # build ORDER...
  grep -q "library133 done\|library133 stopped" "$L/tables-$1.log" 2>/dev/null && return 0
  OMP_NUM_THREADS=1 python3 $R/stage153/tables153.py --also "$W/own8" -- --enwik8 "$E8" --enwik9 "$E9" \
    --out "$W/tables" --orders "$@" $SIZES > "$L/tables-$1.log" 2>&1
}
if ! [ -e "$W/states/done" ]; then
  free=$(df -BM --output=avail "$W" | tail -1 | tr -dc 0-9)
  [ "$free" -ge 4500 ] || { echo "the disk has $free MB free, the reading asks for 4500"; exit 1; }
  if ! [ -e "$W/tables/done" ]; then
    FREE=$(free_gb)
    if [ "$CORES" -ge 4 ] && [ "$FREE" -ge 12 ]; then  # three processes: a process takes up to 4 GB of memory
      build 32 24 16 &
      p1=$!
      build 12 &
      p2=$!
      build 8 &
      p3=$!
      wait $p1 $p2 $p3
      GROUPS_OF="32 12 8"
    elif [ "$FREE" -ge 10 ]; then
      build 32 24 16 &
      p1=$!
      build 12 8 &
      p2=$!
      wait $p1 $p2
      GROUPS_OF="32 12"
    else
      build 32 24 16
      build 12 8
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
  say "the tables of the library: $(cat "$W/tables/$SIZE/bytes.txt") bytes of enwik9 counted"
  OMP_NUM_THREADS=$CORES python3 $R/stage139/prepare139.py --text "$W/own8" --enwik8 "$E8" --source "$MEM" \
    --pairs-from "$KEEP" --cache "$W/cache-own" > "$L/prepare.log" 2>&1 \
    || { echo "prepare139.py failed: $L/prepare.log"; exit 1; }
  OMP_NUM_THREADS=$CORES python3 $R/stage144/states144.py --keep "$KEEP" --out "$W/states" --text "$W/own8" \
    --cache "$W/cache-own" --foreign "$W/tables/$SIZE" --split test > "$L/states.log" 2>&1
  [ -e "$W/states/done" ] || { echo "states144.py failed: $L/states.log"; exit 1; }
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
python3 show189.py --asked "$W/own-asked.json" --answers "$W/answers.jsonl" > "$W/answers.txt.new" 2> "$L/show.err" \
  || { echo "show189.py failed: $L/show.err"; exit 1; }
mv "$W/answers.txt.new" "$W/answers.txt"
cat "$W/answers.txt"
say "own189 done: $W/answers.txt"
