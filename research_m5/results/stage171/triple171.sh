#!/bin/bash
# Stage 171 in the notebook: the triple -- a search, the reading, an edit -- next to the reference, made again from
# public files; triple162.sh of stage 162 with one more text and a judge.  After chain153.sh (the school texts, the
# word counts) the texts of the triple are made:
#   alone  every real question alone on its page (stage162/text162.py)
#   find   the page a search with no weights found for the question (stage156/text156.py)
#   sole   every real question alone on the page the search found first (stage168/text168.py; cut out of find)
#   edit   the page edited: as it is, the answer of another question, a made string (stage159/text159.py)
# The cell with the library reads each (one more pass over enwik9 for the tables of these texts), the ready device
# (MX_FIRST and MX_READY) reads the answers, GPT-2 small is taught as in stage 149 in the first school text and
# reads the same answers (stage162/tune162.py), stage162/decide162.py prints both side by side; silence171.py
# prints the page found first and silence by the judge (MX_JUDGE on top of MX_JUDGE_FIRST: found of stage 158 on
# whole-6; without them the reader is its own judge).
# The variables of chain153.sh, and: MX_READY (needed here), MX_JUDGE, MX_JUDGE_FIRST, MX_DEVICE (auto), MX_GPT
# (gpt2: a name the hub knows or a folder), MX_GPT_PYTHON (python3), MX_REFERENCE=0: the reference is not taught,
# MX_TRIPLE: the texts to make (default: alone find sole edit; in a trial, MX_QUICK=1: alone).  A step that is done
# is not done again.
E8=${MX_ENWIK8:?the path of enwik8}
E9=${MX_ENWIK9:?the path of enwik9}
SQUAD=${MX_SQUAD:?the folder with train-v1.1.json and dev-v1.1.json}
W=${MX_WORK:?the folder everything is kept in}
MEM=${MX_MEMORY:?the memory of enwik8 (stage133/prepare133.py)}
KEEP=${MX_KEEP:?the kept cell}
TAKEN=${MX_TAKEN:?the subjects left out of the school}
FIRST=${MX_FIRST:?the first reading of the ready device}
READY=${MX_READY:?the ready second reader on top of MX_FIRST}
CORES=${MX_CORES:-2}
QUICK=${MX_QUICK:-0}
DEVICE=${MX_DEVICE:-auto}
GPT=${MX_GPT:-gpt2}
GPTPY=${MX_GPT_PYTHON:-python3}
REFERENCE=${MX_REFERENCE:-1}
JUDGE=${MX_JUDGE:-}
JUDGE_FIRST=${MX_JUDGE_FIRST:-}
if [ "$QUICK" = 1 ]; then NAMES=${MX_TRIPLE:-alone}; else NAMES=${MX_TRIPLE:-alone find sole edit}; fi
case "$W$E8$E9$SQUAD$MEM$KEEP$TAKEN$FIRST$READY$JUDGE$JUDGE_FIRST" in *" "*) echo "a path has a space in it"; exit 1;; esac
for n in $NAMES; do
  case "$n" in alone|find|sole|edit) ;; *) echo "MX_TRIPLE: alone, find, sole, edit"; exit 1;; esac
done
cd "$(dirname "$0")/../stage162" || exit 1
R=..
T=$W/triple
L=$T/logs
COUNTS=$W/word-counts.npz
SCHOOL=$W/school/school8
PROBES=$W/school/school-probes.jsonl
NAME=$(basename "$READY" .pt)
for f in "$E8" "$E9" "$SQUAD/train-v1.1.json" "$SQUAD/dev-v1.1.json" "$TAKEN" "$MEM/meta.json" "$KEEP" "$FIRST" \
         "$READY" "$SCHOOL" "$PROBES" "$COUNTS"; do
  [ -s "$f" ] || { echo "$f is not there (chain153.sh first)"; exit 1; }
done
if [ -n "$JUDGE$JUDGE_FIRST" ]; then
  [ -s "$JUDGE" ] && [ -s "$JUDGE_FIRST" ] || { echo "MX_JUDGE and MX_JUDGE_FIRST: both, or neither"; exit 1; }
fi
mkdir -p "$L" "$T/ll" "$T/states" || exit 1
say() { echo "$(date -u +%H:%M:%S) $*"; }
free_gb() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }

# the texts
HAVE=""
for n in $NAMES; do
  case "$n" in
    alone)
      grep -q "^alone8: " "$L/text162.log" 2>/dev/null && [ -s "$T/alone8" ] || python3 -I text162.py \
        --school "$SCHOOL" --probes "$PROBES" --out "$T" > "$L/text162.log" 2>&1 \
        || { echo "text162.py failed: $L/text162.log"; exit 1; };;
    find)
      grep -q "^find8: " "$L/text156.log" 2>/dev/null && [ -s "$T/find8" ] || python3 -I $R/stage156/text156.py \
        --train "$SQUAD/train-v1.1.json" --dev "$SQUAD/dev-v1.1.json" --enwik8 "$E8" --taken "$TAKEN" \
        --probes "$PROBES" --out "$T" > "$L/text156.log" 2>&1 \
        || { echo "text156.py failed: $L/text156.log"; exit 1; };;
    sole)
      if ! [ -s "$T/find8" ] || ! [ -s "$T/find-probes.jsonl" ]; then
        say "sole: the pages of the search are not made (find comes before sole), the page found first is left out"
        continue
      fi
      grep -q "^sole8: " "$L/text168.log" 2>/dev/null && [ -s "$T/sole8" ] || python3 -I $R/stage168/text168.py \
        --find "$T/find8" --probes "$T/find-probes.jsonl" --out "$T" > "$L/text168.log" 2>&1 \
        || { echo "text168.py failed: $L/text168.log"; exit 1; };;
    edit)
      if ! [ -s "$W/school/school-probes-3.jsonl" ]; then
        say "edit: the school text 3 is not made (MX_TEXTS), the edited pages are left out"
        continue
      fi
      grep -q "^known8: " "$L/text159.log" 2>/dev/null && [ -s "$T/edit8" ] || python3 -I $R/stage159/text159.py \
        --train "$SQUAD/train-v1.1.json" --dev "$SQUAD/dev-v1.1.json" --enwik8 "$E8" --taken "$TAKEN" \
        --probes "$PROBES" --school-probes "$W/school/school-probes-3.jsonl" --out "$T" > "$L/text159.log" 2>&1 \
        || { echo "text159.py failed: $L/text159.log"; exit 1; };;
  esac
  HAVE="$HAVE $n"
done
[ -n "$HAVE" ] || { echo "no text is made"; exit 1; }
say "the texts of the triple:$HAVE"

# the tables of the library for these texts: one more pass over enwik9
if [ "$QUICK" = 1 ]; then
  SIZES="--sizes 90 --last 90"
  FOREIGN=$T/tables/size-00090
else
  SIZES=""
  FOREIGN=$T/tables/size-00900
fi
TODO=""
ALSO=""
for n in $HAVE; do
  [ -e "$T/states/$n/done" ] && continue
  TODO="$TODO $n"
  ALSO="$ALSO $T/${n}8"
done
build() {  # build ORDER...
  grep -q "library133 done\|library133 stopped" "$L/tables-$1.log" 2>/dev/null && return 0
  OMP_NUM_THREADS=1 python3 $R/stage153/tables153.py --also $ALSO -- --enwik8 "$E8" --enwik9 "$E9" \
    --out "$T/tables" --orders "$@" $SIZES > "$L/tables-$1.log" 2>&1
}
if [ -n "$TODO" ]; then
  if ! [ -e "$T/tables/done" ]; then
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
    touch "$T/tables/done"
  fi
  say "the tables of the library: $(cat "$FOREIGN/bytes.txt") bytes of enwik9 counted"
  # the cell reads every text once
  for n in $TODO; do
    OMP_NUM_THREADS=$CORES python3 $R/stage139/prepare139.py --text "$T/${n}8" --enwik8 "$E8" --source "$MEM" \
      --pairs-from "$KEEP" --cache "$T/cache-$n" > "$L/prepare-$n.log" 2>&1 \
      || { echo "prepare139.py failed: $L/prepare-$n.log"; exit 1; }
    OMP_NUM_THREADS=$CORES python3 $R/stage144/states144.py --keep "$KEEP" --out "$T/states/$n" --text "$T/${n}8" \
      --cache "$T/cache-$n" --foreign "$FOREIGN" --split test > "$L/states-$n.log" 2>&1
    [ -e "$T/states/$n/done" ] || { echo "states144.py failed: $L/states-$n.log"; exit 1; }
    python3 -c 'import os, shutil, sys
path = os.path.abspath(sys.argv[1])
assert os.path.basename(path).startswith("cache-") and "/triple/" in path and os.path.isdir(path)
shutil.rmtree(path)' "$T/cache-$n"
    say "$n: the states of the cell are kept"
  done
  # the tables are not needed any more
  python3 -c 'import glob, os, shutil, sys
path = os.path.abspath(sys.argv[1])
assert path.endswith("/triple/tables") and os.path.isdir(path)
shutil.rmtree(path)
for name in glob.glob(os.path.join(sys.argv[2], "tables-*.log")):  # the logs of tables that are not there any more
    os.replace(name, name + ".old")' "$T/tables" "$L"
fi

# the ready device reads the answers, as many texts at a time as there are cores (at most three)
read2() {  # read2 TEXT
  grep -q "POINT148 .* reads " "$L/read-$NAME-$1.log" 2>/dev/null && [ -s "$T/ll/$NAME.$1.npy" ] && return 0
  OMP_NUM_THREADS=1 python3 $R/stage148/point148.py read --first "$FIRST" --again "$READY" --counts "$COUNTS" \
    --states "$T/states/$1" --out "$T/ll/$NAME.$1.npy" > "$L/read-$NAME-$1.log" 2>&1
}
AT=$CORES
[ "$AT" -gt 3 ] && AT=3
FREE=$(free_gb)
[ "$AT" -gt $((FREE / 4)) ] && AT=$((FREE / 4))
[ "$AT" -lt 1 ] && AT=1
PIDS=""
i=0
for n in $HAVE; do
  read2 "$n" &
  PIDS="$PIDS $!"
  i=$((i + 1))
  if [ $((i % AT)) = 0 ]; then
    wait $PIDS
    PIDS=""
  fi
done
[ -n "$PIDS" ] && wait $PIDS
for n in $HAVE; do
  grep -q "POINT148 .* reads " "$L/read-$NAME-$n.log" || { echo "the reading failed: $L/read-$NAME-$n.log"; exit 1; }
done
say "the device has read:$HAVE"

# the reference: GPT-2 small, taught as in stage 149, reads the same answers (what it has read is not read again)
if [ "$REFERENCE" = 1 ] && "$GPTPY" -c "import transformers" 2>/dev/null; then
  DONE=0
  grep -q "TUNE162 done" "$L/tune162.log" 2>/dev/null && [ -s "$T/gpt162.pt" ] && DONE=1
  READS=""
  [ "$DONE" = 1 ] && [ -s "$T/gpt162.school.jsonl" ] || READS="--read school $SCHOOL $PROBES valid any"
  for n in $HAVE; do
    [ "$DONE" = 1 ] && [ -s "$T/gpt162.$n.jsonl" ] && continue
    case "$n" in
      alone) READS="$READS --read alone $T/alone8 $T/alone-probes.jsonl taught any";;
      find) READS="$READS --read find $T/find8 $T/find-probes.jsonl taught all,valid";;
      sole) READS="$READS --read sole $T/sole8 $T/sole-probes.jsonl taught any";;
      edit) READS="$READS --read edit $T/edit8 $T/edit-probes.jsonl taught any";;
    esac
  done
  if [ -n "$READS" ]; then
    TRIAL=""
    [ "$QUICK" = 1 ] && TRIAL="--pages 40 --first 40 --epochs 1"
    OMP_NUM_THREADS=$CORES "$GPTPY" tune162.py --model "$GPT" --school "$SCHOOL" --probes "$PROBES" \
      --save "$T/gpt162.pt" --out "$T" --device "$DEVICE" $TRIAL $READS > "$L/tune162.new" 2>&1
    cat "$L/tune162.new" >> "$L/tune162.log"
    grep -q "TUNE162 done" "$L/tune162.new" || { echo "tune162.py failed: $L/tune162.log"; exit 1; }
  fi
  say "the reference has read: $(grep "kept epoch\|kept weights" "$L/tune162.log" | tail -n 1 | cut -c1-120)"
else
  say "the reference is not taught (MX_REFERENCE=0 or no transformers)"
fi
SOME=""
for n in alone find edit; do
  case " $HAVE " in *" $n "*) ;; *) SOME="--some";; esac
done
[ "$QUICK" = 1 ] && SOME="--some"
[ -s "$T/gpt162.school.jsonl" ] || SOME="--some"
python3 decide162.py --data "$T" --find "$T" --edit "$T" --study "$T" --reader "$NAME" $SOME \
  || { echo "decide162.py failed"; exit 1; }
case " $HAVE " in *" sole "*)
  TRIAL=""
  [ "$QUICK" = 1 ] && TRIAL="--some"
  WHO=""
  [ -n "$JUDGE" ] && WHO="--judge $JUDGE --judge-first $JUDGE_FIRST"
  python3 $R/stage171/silence171.py --data "$T" --first "$FIRST" --again "$READY" --counts "$COUNTS" $WHO $TRIAL \
    || { echo "silence171.py failed"; exit 1; };;
esac
say "triple171 done"
