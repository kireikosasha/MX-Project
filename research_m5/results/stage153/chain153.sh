#!/bin/bash
# Stage 153 (named in README before the run), the part that needs no graphics card: the pointer line from public files
# with the library of the 900 MB of enwik9 -- everything the notebook colab/reader_153.ipynb needs before a reader is
# taught.  The programs of the earlier stages are run unchanged:
#   the school texts of SQuAD (stage145/text145.py, stage151/text151.py);
#   the tables of the library for all the texts in one pass over enwik9 (tables153.py over stage133/library133.py);
#   for every school text its features from the memory of enwik8 (stage139/prepare139.py) and the states of the cell
#   on its pages (stage144/states144.py); the features (2.4 GB a text) are removed when the states are kept;
#   the states of the cell on the valid megabyte of enwik8 (the plain text of the second readers) and on its test;
#   the word counts (stage146/point146.py counts); what is kept of the first reading (stage148/point148.py collect);
#   the ready pointers read the real questions (point146.py read, point148.py read).
# MX_ENWIK8, MX_ENWIK9: the two files.  MX_SQUAD: the folder with train-v1.1.json and dev-v1.1.json.  MX_WORK: the
# folder everything is kept in (no spaces in its path).  MX_MEMORY: the memory of enwik8 (stage133/prepare133.py).
# MX_KEEP: the kept cell.  MX_TAKEN: the subjects left out of the school (colab/pointers/taken.jsonl).  MX_SEEK and
# MX_AGAIN: the ready pointers seek-squad and again-squad.  MX_FIRST: the first reading the new readers stand on
# (default: MX_SEEK).  MX_READY: a ready second reader taught on top of MX_FIRST (stage 151: again-more on whole-3);
# it reads the real questions too.  MX_TEXTS: how many of the four more school texts are made (default 4).  MX_CORES:
# the cores of the machine (default 2).  MX_QUICK=1: a trial -- the library is 90 MB of enwik9, the test of enwik8 is
# not read.
# A step that is done is not done again.  "bash chain153.sh texts" makes the school texts only (the memory of enwik8
# is not needed for them).
E8=${MX_ENWIK8:?the path of enwik8}
E9=${MX_ENWIK9:?the path of enwik9}
SQUAD=${MX_SQUAD:?the folder with train-v1.1.json and dev-v1.1.json}
W=${MX_WORK:?the folder everything is kept in}
MEM=${MX_MEMORY:?the memory of enwik8 (stage133/prepare133.py)}
KEEP=${MX_KEEP:?the kept cell}
TAKEN=${MX_TAKEN:?the subjects left out of the school}
SEEK=${MX_SEEK:?the ready pointer seek-squad}
AGAIN=${MX_AGAIN:?the ready second reader again-squad}
FIRST=${MX_FIRST:-$SEEK}
READY=${MX_READY:-}
TEXTS=${MX_TEXTS:-4}
CORES=${MX_CORES:-2}
QUICK=${MX_QUICK:-0}
case "$W$E8$E9$SQUAD$MEM$KEEP$TAKEN$SEEK$AGAIN$FIRST$READY" in *" "*) echo "a path has a space in it"; exit 1;; esac
case "$TEXTS" in 0|1|2|3|4) ;; *) echo "MX_TEXTS is 0..4"; exit 1;; esac
cd "$(dirname "$0")" || exit 1
R=..
L=$W/logs
F=$(basename "$FIRST" .pt)
C=$W/cache/$F
COUNTS=$W/word-counts.npz
mkdir -p "$L" "$W/school" "$W/states" "$C" "$W/ll" || exit 1
for f in "$E8" "$SQUAD/train-v1.1.json" "$SQUAD/dev-v1.1.json" "$TAKEN"; do
  [ -s "$f" ] || { echo "$f is not there"; exit 1; }
done
say() { echo "$(date -u +%H:%M:%S) $*"; }
free_gb() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }  # the memory that can be taken, GB

# the school texts
grep -q "^school8: " "$L/text145.log" 2>/dev/null || python3 -I $R/stage145/text145.py \
  --train "$SQUAD/train-v1.1.json" --dev "$SQUAD/dev-v1.1.json" --enwik8 "$E8" --taken "$TAKEN" --out "$W/school" \
  > "$L/text145.log" 2>&1 || { echo "text145.py failed: $L/text145.log"; exit 1; }
NUMS=""
if [ "$TEXTS" != 0 ]; then
  grep -q "^more schools: " "$L/text151.log" 2>/dev/null || python3 -I $R/stage151/text151.py \
    --train "$SQUAD/train-v1.1.json" --dev "$SQUAD/dev-v1.1.json" --taken "$TAKEN" --school "$W/school/school8" \
    --probes "$W/school/school-probes.jsonl" --files "$TEXTS" --out "$W/school" > "$L/text151.log" 2>&1 \
    || { echo "text151.py failed: $L/text151.log"; exit 1; }
  NUMS=$(grep -o "^school8-[0-9]*" "$L/text151.log" | sed 's/school8-//')
fi
say "the school texts: school8 $(for n in $NUMS; do printf 'school8-%s ' "$n"; done)"
[ "$1" = texts ] && exit 0
for f in "$E9" "$MEM/meta.json" "$KEEP" "$SEEK" "$AGAIN" "$FIRST" ${READY:+"$READY"}; do
  [ -s "$f" ] || { echo "$f is not there"; exit 1; }
done

# the tables of the library for all the texts: one pass over enwik9, the orders shared by the processes
if [ "$QUICK" = 1 ]; then
  SIZES="--sizes 90 --last 90"
  FOREIGN=$W/tables/size-00090
else
  SIZES=""
  FOREIGN=$W/tables/size-00900
fi
ALSO=$W/school/school8
for n in $NUMS; do ALSO="$ALSO $W/school/school8-$n"; done
build() {  # build ORDER...
  grep -q "library133 done\|library133 stopped" "$L/tables-$1.log" 2>/dev/null && return 0
  OMP_NUM_THREADS=1 python3 tables153.py --also $ALSO -- --enwik8 "$E8" --enwik9 "$E9" --out "$W/tables" \
    --orders "$@" $SIZES > "$L/tables-$1.log" 2>&1
}
if ! [ -e "$W/tables/done" ]; then
  FREE=$(free_gb)
  if [ "$CORES" -ge 4 ] && [ "$FREE" -ge 11 ]; then  # three processes: a process takes up to 4 GB of memory
    build 32 24 16 &
    build 12 &
    build 8 &
    wait
    GROUPS_OF="32 12 8"
  elif [ "$FREE" -ge 10 ]; then
    build 32 24 16 &
    build 12 8 &
    wait
    GROUPS_OF="32 12"
  else  # the memory is short: one process after another
    say "the tables are counted by one process at a time: $FREE GB of memory can be taken"
    build 32 24 16
    build 12 8
    GROUPS_OF="32 12"
  fi
  for g in $GROUPS_OF; do
    grep -q "library133 done\|library133 stopped" "$L/tables-$g.log" || { echo "the tables failed: $L/tables-$g.log"; exit 1; }
  done
  for k in 8 12 16 24 32; do
    [ -s "$FOREIGN/order-$k.pair.npy" ] || { echo "no table of order $k in $FOREIGN"; exit 1; }
  done
  touch "$W/tables/done"
fi
[ -s "$FOREIGN/bytes.txt" ] || { echo "no tables of the library in $FOREIGN"; exit 1; }
say "the tables of the library: $(cat "$FOREIGN/bytes.txt") bytes of enwik9 counted"

# the cell reads every text once
states() {  # states NAME TEXT CACHE SPLIT
  [ -e "$W/states/$1/done" ] && return 0
  OMP_NUM_THREADS=$CORES python3 $R/stage144/states144.py --keep "$KEEP" --out "$W/states/$1" --text "$2" \
    --cache "$3" --foreign "$FOREIGN" --split "$4" >> "$L/states.log" 2>&1
  [ -e "$W/states/$1/done" ]
}
school() {  # school N: the text number N (1: the school of stage 145, with the real questions in its valid part)
  local n=$1 text name
  if [ "$n" = 1 ]; then
    text=$W/school/school8
    name=squad-school
    [ -e "$W/states/squad-school/done" ] && [ -e "$W/states/squad-valid/done" ] && return 0
  else
    text=$W/school/school8-$n
    name=school-$n
    [ -e "$W/states/$name/done" ] && return 0
  fi
  OMP_NUM_THREADS=$CORES python3 $R/stage139/prepare139.py --text "$text" --enwik8 "$E8" --source "$MEM" \
    --pairs-from "$KEEP" --cache "$W/cache-school-$n" > "$L/prepare-$n.log" 2>&1 || return 1
  states "$name" "$text" "$W/cache-school-$n" test || return 1
  if [ "$n" = 1 ]; then
    states squad-valid "$text" "$W/cache-school-$n" valid || return 1
  fi
  python3 -c 'import os, shutil, sys
path = os.path.abspath(sys.argv[1])
assert os.path.basename(path).startswith("cache-school-") and os.path.isdir(path)
shutil.rmtree(path)' "$W/cache-school-$n"
}
for n in 1 $NUMS; do
  school "$n" || { echo "the states of the school text $n failed: $L/prepare-$n.log, $L/states.log"; exit 1; }
  say "the school text $n: the states of the cell are kept"
done
states plain "$E8" "$MEM" valid || { echo "the states of plain text failed: $L/states.log"; exit 1; }
if [ "$QUICK" != 1 ]; then
  states enwik8-test "$E8" "$MEM" test || { echo "the states of the test of enwik8 failed: $L/states.log"; exit 1; }
fi
say "plain text: the states of the cell are kept"

# the word counts of the taught part of enwik8
[ -s "$COUNTS" ] || python3 $R/stage146/point146.py counts --enwik8 "$E8" --out "$COUNTS" > "$L/counts.log" 2>&1 \
  || { echo "the word counts failed: $L/counts.log"; exit 1; }

# what is kept of the first reading, as many texts at a time as there are cores (at most three)
collect() {  # collect TEXT STATES
  grep -q "POINT148 collect " "$L/collect-$F-$1.log" 2>/dev/null && [ -s "$C/$1.npz" ] && return 0
  OMP_NUM_THREADS=1 python3 $R/stage148/point148.py collect --first "$FIRST" --counts "$COUNTS" --states "$2" \
    --out "$C/$1.npz" > "$L/collect-$F-$1.log" 2>&1
}
AT=$CORES
[ "$AT" -gt 3 ] && AT=3
FREE=$(free_gb)
[ "$AT" -gt $((FREE / 4)) ] && AT=$((FREE / 4))  # a process takes up to 4 GB of memory
[ "$AT" -lt 1 ] && AT=1
i=0
for pair in squad-school:squad-school $(for n in $NUMS; do printf 'school-%s:school-%s ' "$n" "$n"; done) \
            plain:plain squad-valid:squad-valid; do
  collect "${pair%%:*}" "$W/states/${pair##*:}" &
  i=$((i + 1))
  [ $((i % AT)) = 0 ] && wait
done
wait
for text in squad-school $(for n in $NUMS; do printf 'school-%s ' "$n"; done) plain squad-valid; do
  grep -q "POINT148 collect " "$L/collect-$F-$text.log" || { echo "collect failed: $L/collect-$F-$text.log"; exit 1; }
done
say "the first reading of $F is kept for every text"

# the ready pointers read the real questions (and, not in a trial, the test of enwik8)
read1() {  # read1 HEAD TEXT: a first reading alone
  local name
  name=$(basename "$1" .pt)
  grep -q "POINT146 .* reads " "$L/read-$name-$2.log" 2>/dev/null && [ -s "$W/ll/$name.$2.npy" ] && return 0
  OMP_NUM_THREADS=1 python3 $R/stage146/point146.py read --counts "$COUNTS" --states "$W/states/$2" --head "$1" \
    --out "$W/ll/$name.$2.npy" > "$L/read-$name-$2.log" 2>&1
}
read2() {  # read2 FIRST AGAIN TEXT: both readings
  local name
  name=$(basename "$2" .pt)
  grep -q "POINT148 .* reads " "$L/read-$name-$3.log" 2>/dev/null && [ -s "$W/ll/$name.$3.npy" ] && return 0
  OMP_NUM_THREADS=1 python3 $R/stage148/point148.py read --first "$1" --again "$2" --counts "$COUNTS" \
    --states "$W/states/$3" --out "$W/ll/$name.$3.npy" > "$L/read-$name-$3.log" 2>&1
}
read1 "$SEEK" squad-valid &
read2 "$SEEK" "$AGAIN" squad-valid &
wait
if [ "$F" != "$(basename "$SEEK" .pt)" ]; then
  read1 "$FIRST" squad-valid || exit 1
fi
if [ -n "$READY" ]; then
  read2 "$FIRST" "$READY" squad-valid || exit 1
fi
if [ "$QUICK" != 1 ]; then
  read1 "$FIRST" enwik8-test || exit 1
fi
grep -q "POINT146 .* reads " "$L/read-$(basename "$SEEK" .pt)-squad-valid.log" || { echo "the reading failed: $L"; exit 1; }
grep -q "POINT148 .* reads " "$L/read-$(basename "$AGAIN" .pt)-squad-valid.log" || { echo "the reading failed: $L"; exit 1; }
say "chain153 done"
