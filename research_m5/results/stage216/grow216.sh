#!/bin/bash
# Stage 216, the notebook colab/grow_216.ipynb: a ladder of cells of words.  Stage 209: over a dictionary counted
# from the library a small net of our own that reads words (889 080 weights, 24 minutes of school on 89 MB of plain
# text) lifts the reader of the device from 55.8 % to 59.6 % at home.  Here the whole device is built from nothing,
# and the cell of words -- the only net under the reader -- is taught on more text and made wider:
#   the texts: the school texts of SQuAD and every real question alone under its page (stage187/device187.sh texts),
#     the five other sets (stage188/text188.py); the texts of the test must be the texts of the processor;
#   the dictionary: the vectors of words counted from the first MX_LIBRARY_MB of the library (stage201/kind201.py
#     vectors: the pairs of neighbour words, a decomposition, nothing is taught), or a ready one (MX_VECTORS);
#   a cell after a cell, each HIDDEN:MB:EPOCHS -- so many units a half, taught on the first MB of the library so
#     many epochs to tell the next word and the word before (cell216.py teach), on a graphics card if there is one;
#   the cell reads every text beside the dictionary (cell216.py states --kind mix), what the reader takes of a text
#     is kept with no pointer (stage186/free186.py collect), the reader of the device (stage177/span177.py teach
#     --attend 24 --blind: 128 units, 1 layer) is taught over them; its epoch is chosen by the dev half of the
#     questions alone;
#   the answers (span177.py read) and decide216.py: the exact match and F1 by the rules of SQuAD, what a reader
#     keeps of its home number on the questions of other people, the numbers of the processor, the rules of README.
# MX_ENWIK8: the file (the texts are laid into it).  MX_LIBRARY: the text the dictionary is counted from and the
# cells are taught on (enwik9).  MX_LIBRARY_MB: so many MB of it for the dictionary, a multiple of 90 (default 900;
# 90 in a trial).  MX_VECTORS: a dictionary that is counted already (then it is not counted here).  MX_SQUAD: the
# folder with train-v1.1.json and dev-v1.1.json.  MX_MRQA: the folder with NAME.jsonl.gz of the five sets.
# MX_WORK: the folder everything is kept in (no spaces in its path).  MX_TAKEN: the subjects left out of the school
# (colab/pointers/taken.jsonl).  MX_RUNGS: the cells, each HIDDEN:MB:EPOCHS (default: 256:89:2 256:356:1 512:356:1
# 512:890:1 on a card, 256:89:2 on the processor).  MX_CORES: the cores of the machine (default 2).
# MX_DEVICE: auto, cuda, cpu (default auto).  MX_SPAN_EPOCHS: the epochs of a reader (default 5).  MX_BASE: a
# folder with mix.{alone,o1,o2}.jsonl of stage 209 (the pairs of answers against the first cell of the processor).
# MX_QUICK=1: a trial -- the first 200000 bytes of every text, one school text, every cell is taught on 2 MB of
# text a fifth of an epoch, a reader sees 20 blocks in one epoch and answers the dev parts only (MX_QUICK_BYTES,
# MX_QUICK_BLOCKS: other sizes of the trial).  MX_LEAN=1: the states of a cell (9 GB) are removed as soon as they
# are not asked for again: those of the school texts when its reader is taught, the rest when it has answered.
# A step that is done is not done again.  If the card fails a step, the step is done on the processor.
E8=${MX_ENWIK8:?the path of enwik8}
SQUAD=${MX_SQUAD:?the folder with train-v1.1.json and dev-v1.1.json}
SETS=${MX_MRQA:?the folder with the files of the five other sets}
LIB=${MX_LIBRARY:?the text the dictionary is counted from and the cells are taught on}
W=${MX_WORK:?the folder everything is kept in}
TAKEN=${MX_TAKEN:?the subjects left out of the school}
CORES=${MX_CORES:-2}
QUICK=${MX_QUICK:-0}
DEVICE=${MX_DEVICE:-auto}
EPOCHS=${MX_SPAN_EPOCHS:-5}
LEAN=${MX_LEAN:-0}
case "$W$E8$SQUAD$SETS$LIB$TAKEN${MX_VECTORS:-}${MX_BASE:-}" in *" "*) echo "a path has a space in it"; exit 1;; esac
cd "$(dirname "$0")" || exit 1
R=..
L=$W/logs
T=$W/texts
O=$W/other
COUNTS=$W/word-counts.npz
SCHOOL=$W/school/school8
PROBES=$W/school/school-probes.jsonl
WANT1=4deb2b9b0f44054ac4455c771f3b2bab80141063b192397a90078dd1201da0b4
WANT2=d7d73f6c3005de3ad747f66d6e2fa71edeae8f100df2dfaf1801473137a4a20b
mkdir -p "$L" "$O" "$W/probes" "$W/vectors" "$W/states" "$W/cache" "$W/rungs" || exit 1
say() { echo "$(date -u +%H:%M:%S) $*"; }
CARD=0
case "$DEVICE" in
  auto) python3 -c 'import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)' 2>/dev/null && CARD=1;;
  cuda*) CARD=1;;
esac
if [ "$DEVICE" = auto ]; then
  [ "$CARD" = 1 ] && DEVICE=cuda || DEVICE=cpu
fi
if [ -n "${MX_RUNGS:-}" ]; then
  RUNGS=$MX_RUNGS
elif [ "$CARD" = 1 ]; then
  RUNGS="256:89:2 256:356:1 512:356:1 512:890:1"
else
  RUNGS="256:89:2"
fi
if [ "$QUICK" = 1 ]; then
  BYTES=${MX_QUICK_BYTES:-200000}; MORE=0; TRIAL="--blocks ${MX_QUICK_BLOCKS:-20}"; EPOCHS=1; PART="--part dev"
  SOME="--trial"; MB=${MX_LIBRARY_MB:-90}
else
  BYTES=0; MORE=4; TRIAL=""; PART=""; SOME=""; MB=${MX_LIBRARY_MB:-900}
fi
LIBSIZE=$(stat -L -c %s "$LIB") || exit 1
NAMES=""
for rung in $RUNGS; do
  case "$rung" in
    [1-9]*:[1-9]*:[0-9]*) ;;
    *) echo "a cell is HIDDEN:MB:EPOCHS, not $rung"; exit 1;;
  esac
  mb=${rung#*:}; mb=${mb%:*}
  [ "$QUICK" = 1 ] || [ "$LIBSIZE" -ge $((mb * 1000000 + 1000000)) ] \
    || { echo "$LIB is shorter than the $mb MB of the cell $rung and 1 MB for the look"; exit 1; }
  NAMES="$NAMES $(echo "$rung" | tr : -)"
done
[ $((MB % 90)) = 0 ] && [ "$MB" -ge 90 ] || { echo "MX_LIBRARY_MB is a multiple of 90, not $MB"; exit 1; }
if [ -n "${MX_VECTORS:-}" ]; then
  VECTORS=$MX_VECTORS
  [ -s "$VECTORS" ] || { echo "$VECTORS is not there"; exit 1; }
else
  VECTORS=$W/vectors/counted-$(printf %05d "$MB").npz
fi

# 1. the texts of SQuAD: the school texts and every real question alone under its page (the cell, enwik9 and the
#    memory of enwik8 are not asked for by this step of device187.sh: their names only fill its settings)
texts_there() {
  [ -s "$T/alone8" ] && [ -s "$T/alone-probes.jsonl" ] && grep -q "the texts of the test" "$L/texts187.log" 2>/dev/null \
    && { [ "$MORE" = 0 ] || grep -q "^more schools: " "$L/text151.log" 2>/dev/null; }
}
if ! texts_there; then
  MX_ENWIK8=$E8 MX_ENWIK9=$E8 MX_SQUAD=$SQUAD MX_WORK=$W MX_MEMORY=$W MX_KEEP=$W MX_TAKEN=$TAKEN MX_TEXTS=$MORE \
    MX_EDIT=0 MX_CORES=$CORES bash $R/stage187/device187.sh texts > "$L/texts187.log" 2>&1 \
    || { echo "the texts failed: $L/texts187.log"; tail -n 3 "$L/texts187.log"; exit 1; }
fi
NUMS=$(grep -o "^school8-[0-9]*" "$L/text151.log" 2>/dev/null | sed 's/school8-//')
[ "$MORE" = 0 ] && NUMS=""
SCHOOLS="school-1"
for n in $NUMS; do SCHOOLS="$SCHOOLS school-$n"; done
say "the texts of SQuAD: $SCHOOLS alone (alone8 is the text of the processor, byte for byte)"

# 2. the word counts of the taught part of enwik8, the answers people gave, the answers of the taught parts
[ -s "$COUNTS" ] || python3 $R/stage146/point146.py counts --enwik8 "$E8" --out "$COUNTS" > "$L/counts.log" 2>&1 \
  || { echo "the word counts failed: $L/counts.log"; exit 1; }
grep -q "^gold175: " "$L/gold.log" 2>/dev/null && [ -s "$W/gold.json" ] || python3 -I $R/stage175/gold175.py \
  --dev "$SQUAD/dev-v1.1.json" --out "$W/gold.json" > "$L/gold.log" 2>&1 || { echo "gold175.py failed: $L/gold.log"; exit 1; }
taught() {  # taught NAME PROBES: the answers of the taught part of a school text
  [ -s "$W/probes/$1.jsonl" ] && return 0
  python3 -I -c 'import json, os, sys
with open(sys.argv[1]) as fh, open(sys.argv[2] + ".new", "w") as out:
    for line in fh:
        if json.loads(line)["split"] == "test":
            out.write(line)
os.replace(sys.argv[2] + ".new", sys.argv[2])' "$2" "$W/probes/$1.jsonl"
}
taught school-1 "$PROBES" || { echo "the probes of the school text 1 failed"; exit 1; }
for n in $NUMS; do
  taught "school-$n" "$W/school/school-probes-$n.jsonl" || { echo "the probes of the school text $n failed"; exit 1; }
done

# 3. the questions of other people: the five sets of stage 188, the texts of the processor
if ! grep -q "^gold: " "$L/text188.log" 2>/dev/null || ! [ -s "$O/other8-1" ] || ! [ -s "$O/other8-2" ]; then
  python3 -I $R/stage188/text188.py --sets "$SETS" --enwik8 "$E8" --out "$O" > "$L/text188.log" 2>&1 \
    || { echo "text188.py failed: $L/text188.log"; exit 1; }
fi
[ "$(sha256sum "$O/other8-1" | cut -d" " -f1)" = $WANT1 ] && [ "$(sha256sum "$O/other8-2" | cut -d" " -f1)" = $WANT2 ] \
  || { echo "the texts of the five sets are not the texts of the processor"; exit 1; }
say "the questions of other people: $(grep -c "" "$O/other-probes-1.jsonl") and $(grep -c "" "$O/other-probes-2.jsonl") questions in two texts (byte for byte the texts of the processor)"

text_of() {  # text_of NAME: the text
  case "$1" in
    school-1) echo "$SCHOOL";;
    school-*) echo "$W/school/school8-${1#school-}";;
    o1) echo "$O/other8-1";;
    o2) echo "$O/other8-2";;
    *) echo "$T/${1}8";;
  esac
}
all_probes_of() {  # all_probes_of NAME: where the answers stand in the whole text
  case "$1" in
    school-*) echo "$W/probes/$1.jsonl";;
    o1) echo "$O/other-probes-1.jsonl";;
    o2) echo "$O/other-probes-2.jsonl";;
    *) echo "$T/$1-probes.jsonl";;
  esac
}
probes_of() {  # probes_of NAME: the answers a reader is asked for; in a trial those of the first bytes of the text
  if [ "$BYTES" = 0 ]; then
    all_probes_of "$1"
  else
    [ -s "$W/probes/first-$1.jsonl" ] || python3 -I -c 'import json, sys
limit = int(sys.argv[3]) - 2000
with open(sys.argv[1]) as fh, open(sys.argv[2], "w") as out:
    out.writelines(line for line in fh if (lambda p: p["at"] + p["length"] < limit)(json.loads(line)))' \
      "$(all_probes_of "$1")" "$W/probes/first-$1.jsonl" "$BYTES" || return 1
    echo "$W/probes/first-$1.jsonl"
  fi
}

# 4. the dictionary: the vectors of words counted from the library, nothing is taught
if [ -n "${MX_VECTORS:-}" ]; then
  say "the dictionary: $VECTORS, counted before"
else
  if ! grep -q "KIND201 vectors: .* get a vector" "$L/vectors-$MB.log" 2>/dev/null || ! [ -s "$VECTORS" ]; then
    [ "$LIBSIZE" -ge $((MB * 1000000)) ] || { echo "$LIB is shorter than $MB MB"; exit 1; }
    OMP_NUM_THREADS=$CORES python3 $R/stage201/kind201.py vectors --text "$LIB" --sizes "$MB" --chunk 90 \
      --out "$W/vectors" > "$L/vectors-$MB.log" 2>&1 \
      || { echo "the dictionary failed: $L/vectors-$MB.log"; tail -n 3 "$L/vectors-$MB.log"; exit 1; }
  fi
  say "the dictionary: $(grep "KIND201 vectors: .* get a vector" "$L/vectors-$MB.log" | sed 's/.*KIND201 vectors: //' \
    | cut -c1-200)"
fi

# 5. a cell after a cell.  The states of a cell are its own; what a reader takes of a text does not depend on them
#    and is kept once for all the cells.
cell_there() { grep -q "CELL216 teach done" "$L/cell-$1.log" 2>/dev/null && [ -s "$W/rungs/$1/cell.pt" ]; }
school_cell() {  # school_cell NAME HIDDEN MB EPOCHS: the cell of words is taught on plain text
  local name=$1 device=$DEVICE size="--bytes $(($3 * 1000000)) --epochs $4"
  cell_there "$name" && return 0
  [ "$QUICK" = 1 ] && size="--bytes 2000000 --look 200000 --epochs 0.2"
  while :; do
    MX_RESULTS=$R OMP_NUM_THREADS=$CORES python3 cell216.py teach --text "$LIB" --vectors "$VECTORS" \
      --out "$W/rungs/$name/cell.pt" --hidden "$2" $size --device "$device" > "$L/cell-$name.log" 2>&1
    cell_there "$name" && return 0
    [ "$device" = cpu ] && return 1
    say "$name: the card failed ($(tail -n 1 "$L/cell-$name.log" | cut -c1-120)), the cell is taught on the processor"
    cp "$L/cell-$name.log" "$L/cell-$name.card.log"
    device=cpu
  done
}
states() {  # states CELL TEXT: the cell reads the text beside the dictionary
  local device
  [ -e "$W/states/$1/$2/done" ] && return 0
  for device in "$DEVICE" cpu; do
    MX_RESULTS=$R OMP_NUM_THREADS=$CORES python3 cell216.py states --cell "$W/rungs/$1/cell.pt" --kind mix \
      --vectors "$VECTORS" --text "$(text_of "$2")" --probes "$(all_probes_of "$2")" --out "$W/states/$1/$2" \
      --bytes "$BYTES" --device "$device" > "$L/states-$1-$2.log" 2>&1
    [ -e "$W/states/$1/$2/done" ] && return 0
    [ "$device" = cpu ] && break
    say "$1 on $2: the card failed the reading of the text, it goes on the processor"
  done
  echo "cell216.py states failed: $L/states-$1-$2.log"
  return 1
}
collect() {  # collect CELL TEXT
  local probes
  grep -q "FREE186 collect " "$L/collect-$2.log" 2>/dev/null && [ -s "$W/cache/$2.npz" ] && return 0
  probes=$(probes_of "$2") || return 1
  OMP_NUM_THREADS=1 python3 $R/stage186/free186.py collect --prefix --relative --counts "$COUNTS" \
    --states "$W/states/$1/$2" --probes "$probes" --out "$W/cache/$2.npz" > "$L/collect-$2.log" 2>&1
  grep -q "FREE186 collect " "$L/collect-$2.log" && [ -s "$W/cache/$2.npz" ] \
    || { echo "free186.py collect failed: $L/collect-$2.log"; return 1; }
}
gone() {  # gone CELL TEXT...: the states of the cell on these texts are removed
  local cell=$1 text
  shift
  for text in "$@"; do
    python3 -c 'import os, shutil, sys
path, work = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
assert path.startswith(os.path.join(work, "states") + os.sep) and path.count(os.sep) == work.count(os.sep) + 3, path
shutil.rmtree(path, ignore_errors=True)' "$W/states/$cell/$text" "$W" || return 1
  done
}
taught_rung() { grep -q "SPAN177 teach done" "$L/teach-$1.log" 2>/dev/null && [ -s "$W/rungs/$1/reader.pt" ]; }
teach() {  # teach CELL: the reader of the device over the dictionary and the cell
  local name=$1 tables=same device=$DEVICE schools="" caches="" text
  taught_rung "$name" && return 0
  for text in $SCHOOLS; do
    schools="$schools $W/states/$name/$text"
    caches="$caches $W/cache/$text.npz"
  done
  while :; do
    OMP_NUM_THREADS=$CORES python3 $R/stage177/span177.py teach --counts "$COUNTS" --school $schools \
      --school-cache $caches --dev "$W/states/$name/alone" --dev-cache "$W/cache/alone.npz" --gold "$W/gold.json" \
      --epochs "$EPOCHS" $TRIAL --device "$device" --tables "$tables" --out "$W/rungs/$name/reader.pt" \
      --attend 24 --blind > "$L/teach-$name.log" 2>&1
    taught_rung "$name" && return 0
    [ "$device" = cpu ] && return 1
    if [ "$tables" = same ] && grep -qi "out of memory" "$L/teach-$name.log"; then
      say "$name: the card is out of memory, the states are kept in the memory of the machine"
      tables=cpu
    else
      say "$name: the card failed ($(tail -n 1 "$L/teach-$name.log" | cut -c1-120)), the reader is taught on the processor"
      cp "$L/teach-$name.log" "$L/teach-$name.card.log"
      device=cpu
      tables=same
    fi
  done
}
answered() { grep -q "SPAN177 .* reads " "$L/read-$1-$2.log" 2>/dev/null && [ -s "$W/rungs/$1/answers/reader.$2.jsonl" ]; }
answer() {  # answer CELL TEXT
  local N=$W/rungs/$1 device
  answered "$1" "$2" && return 0
  for device in "$DEVICE" cpu; do
    OMP_NUM_THREADS=$CORES python3 $R/stage177/span177.py read --span "$N/reader.pt" --counts "$COUNTS" \
      --states "$W/states/$1/$2" --cache "$W/cache/$2.npz" --device "$device" --out "$N/answers/reader.$2.jsonl" \
      $PART > "$L/read-$1-$2.log" 2>&1
    answered "$1" "$2" && return 0
    [ "$device" = cpu ] && return 1
    say "$1 on $2: the card failed the reading, it goes on the processor"
  done
  return 1
}
for rung in $RUNGS; do
  name=$(echo "$rung" | tr : -)
  hidden=${rung%%:*}; mb=${rung#*:}; mb=${mb%:*}; epochs=${rung##*:}
  mkdir -p "$W/rungs/$name/answers" "$W/states/$name" || exit 1
  if answered "$name" alone && answered "$name" o1 && answered "$name" o2; then
    say "$name: its answers are there"
    continue
  fi
  t0=$(date +%s)
  school_cell "$name" "$hidden" "$mb" "$epochs" || { echo "the school of the cell failed: $L/cell-$name.log"; exit 1; }
  say "$name: the cell: $(grep "CELL216 teach done" "$L/cell-$name.log" | sed 's/.*kept, \([0-9]*\) weights.*/\1/')" \
    "weights, $(grep "^from right to left" "$L/cell-$name.log" | tail -n 1 \
    | sed 's/.*; on the kept words \([0-9.]*\) bits.*/\1/') bits to tell the word before on the kept words;" \
    "$(( ($(date +%s) - t0) / 60 )) minutes with the reading of the text"
  if ! taught_rung "$name"; then
    t0=$(date +%s)
    for text in $SCHOOLS alone; do
      states "$name" "$text" || exit 1
      collect "$name" "$text" || exit 1
    done
    say "$name: the cell has read $(echo $SCHOOLS alone | wc -w) texts: $(du -sm "$W/states/$name" | cut -f1) MB of" \
      "states, $(( $(date +%s) - t0 )) seconds"
    t0=$(date +%s)
    teach "$name" || { echo "the teaching failed: $L/teach-$name.log"; exit 1; }
    say "$name: the reader: $(grep "teach done" "$L/teach-$name.log" | sed 's/.*SPAN177 //' | cut -c1-110);" \
      "$(( ($(date +%s) - t0) / 60 )) minutes"
  fi
  if [ "$LEAN" = 1 ]; then  # the school texts are not asked for again by this cell
    gone "$name" $SCHOOLS || exit 1
  fi
  for text in alone o1 o2; do
    answered "$name" "$text" && continue
    states "$name" "$text" || exit 1
    collect "$name" "$text" || exit 1
    answer "$name" "$text" || { echo "the reading failed: $L/read-$name-$text.log"; exit 1; }
  done
  say "$name: the answers are given"
  if [ "$LEAN" = 1 ]; then
    gone "$name" alone o1 o2 || exit 1
    say "$name: its states are removed (MX_LEAN=1): $(du -sm "$W/states" | cut -f1) MB of states are left"
  fi
done

BASE=""
[ -n "${MX_BASE:-}" ] && BASE="--base $MX_BASE"
python3 decide216.py --work "$W" --rungs $NAMES --library "$MB" $BASE $SOME || { echo "decide216.py failed"; exit 1; }
say "grow216 done"
