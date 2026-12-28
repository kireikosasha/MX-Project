#!/bin/bash
# Stage 206, the notebook colab/ladder_206.ipynb: a ladder of frozen nets under one reader.  The device is a frozen
# cell that has read and a small reader over its states.  Here the place of the cell is taken, one after another,
# by pre-trained nets of different size that nobody taught to answer -- BERTs of 4 to 110 million weights (they
# read both ways) and GPT-2 (it reads one way, as the cell does) -- and over the frozen states of each the reader
# of the device is taught as blind was (stage 177), exactly as stage 205 did it for the smallest BERT on the
# processor.  Each pair answers the questions of SQuAD alone under their pages and the questions of the five other
# sets of stage 188.  No cell, no table of a library and no enwik9 is needed.
#   the texts: the school texts of SQuAD and every real question alone under its page (stage187/device187.sh texts),
#     the five other sets (stage188/text188.py); the texts of the test must be the texts of the processor;
#   the states of a net on every text (enc206.py: a page is read without the questions under it, no word sees the
#     answer after it; the two last layers, brought to 256 numbers when they are wider);
#   what the reader takes of a text, with no pointer (stage186/free186.py collect);
#   the reader (stage177/span177.py teach --attend 24 --blind), on a graphics card if there is one; its epoch is
#     chosen by the dev half of the questions alone;
#   the answers (span177.py read) and decide206.py: the exact match and F1 by the rules of SQuAD, what a pair keeps
#     of its home number on the questions of other people, the numbers of the processor and the rules of README.
# MX_ENWIK8: the file (the texts are laid into it).  MX_SQUAD: the folder with train-v1.1.json and dev-v1.1.json.
# MX_MRQA: the folder with NAME.jsonl.gz of the five sets.  MX_NETS_DIR: the folder with a folder of every net
# (config.json, the weights, the dictionary).  MX_WORK: the folder everything is kept in (no spaces in its path).
# MX_TAKEN: the subjects left out of the school (colab/pointers/taken.jsonl).  MX_NETS: the nets, by the names of
# their folders (default: tiny mini small medium base gpt2 on a card, tiny on the processor).  MX_PY: a python with
# transformers (default python3).  MX_CORES: the cores of the machine (default 2).  MX_DEVICE: auto, cuda, cpu
# (default auto).  MX_SPAN_EPOCHS: the epochs of a reader (default 5).  MX_QUICK=1: a trial -- the first 200000
# bytes of every text, one school text, a reader sees 20 blocks in one epoch and answers the dev parts only
# (MX_QUICK_BYTES, MX_QUICK_BLOCKS: other sizes of the trial).
# A step that is done is not done again.  If the card fails a step, the step is done on the processor.
E8=${MX_ENWIK8:?the path of enwik8}
SQUAD=${MX_SQUAD:?the folder with train-v1.1.json and dev-v1.1.json}
SETS=${MX_MRQA:?the folder with the files of the five other sets}
NETS_DIR=${MX_NETS_DIR:?the folder with the folders of the nets}
W=${MX_WORK:?the folder everything is kept in}
TAKEN=${MX_TAKEN:?the subjects left out of the school}
PY=${MX_PY:-python3}
CORES=${MX_CORES:-2}
QUICK=${MX_QUICK:-0}
DEVICE=${MX_DEVICE:-auto}
EPOCHS=${MX_SPAN_EPOCHS:-5}
case "$W$E8$SQUAD$SETS$NETS_DIR$TAKEN" in *" "*) echo "a path has a space in it"; exit 1;; esac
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
mkdir -p "$L" "$O" "$W/probes" "$W/nets" || exit 1
say() { echo "$(date -u +%H:%M:%S) $*"; }
gone() {  # gone PATH: a folder of states of a net is removed
  python3 -c 'import os, shutil, sys
path, work = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
assert path.startswith(os.path.join(work, "nets") + os.sep) and "/states" in path, path
if os.path.isdir(path):
    shutil.rmtree(path)' "$1" "$W"
}
CARD=0
case "$DEVICE" in
  auto) $PY -c 'import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)' 2>/dev/null && CARD=1;;
  cuda*) CARD=1;;
esac
if [ "$DEVICE" = auto ]; then
  [ "$CARD" = 1 ] && DEVICE=cuda || DEVICE=cpu
fi
if [ -n "${MX_NETS:-}" ]; then
  NETS=$MX_NETS
elif [ "$CARD" = 1 ]; then
  NETS="tiny mini small medium base gpt2"
else
  NETS="tiny"
fi
for net in $NETS; do
  [ -s "$NETS_DIR/$net/config.json" ] || { echo "the net $net is not in $NETS_DIR"; exit 1; }
done
if [ "$QUICK" = 1 ]; then
  BYTES=${MX_QUICK_BYTES:-200000}; MORE=0; TRIAL="--blocks ${MX_QUICK_BLOCKS:-20}"; EPOCHS=1; PART="--part dev"
  SOME="--trial"
else
  BYTES=0; MORE=4; TRIAL=""; PART=""; SOME=""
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

# 4. a net after a net: its states, the reader over them, the answers
enc() {  # enc NET LOG ARGS...: enc206.py on the card, and on the processor if the card fails
  local net=$1 log=$2 device
  for device in "$DEVICE" cpu; do
    MX_RESULTS=$R OMP_NUM_THREADS=$CORES $PY -I enc206.py "${@:3}" --model "$NETS_DIR/$net" --bytes "$BYTES" \
      --device "$device" > "$log" 2>&1 && return 0
    [ "$device" = cpu ] && return 1
    say "$net: the card failed ($(tail -n 1 "$log" | cut -c1-120)), the net reads on the processor"
    cp "$log" "$log.card"
  done
  return 1
}
states() {  # states NET NAME
  local net=$1 name=$2 N=$W/nets/$1 basis=""
  [ -e "$N/states/$name/done" ] && return 0
  [ -s "$N/basis.npz" ] && basis="--basis $N/basis.npz"
  enc "$net" "$L/states-$net-$name.log" states --text "$(text_of "$name")" --probes "$(all_probes_of "$name")" \
    --out "$N/states/$name" $basis
  [ -e "$N/states/$name/done" ] || { echo "enc206.py failed: $L/states-$net-$name.log"; return 1; }
}
collect() {  # collect NET NAME
  local N=$W/nets/$1 probes
  grep -q "FREE186 collect " "$L/collect-$1-$2.log" 2>/dev/null && [ -s "$N/cache/$2.npz" ] && return 0
  probes=$(probes_of "$2") || return 1
  OMP_NUM_THREADS=1 python3 $R/stage186/free186.py collect --prefix --relative --counts "$COUNTS" \
    --states "$N/states/$2" --probes "$probes" --out "$N/cache/$2.npz" > "$L/collect-$1-$2.log" 2>&1
  grep -q "FREE186 collect " "$L/collect-$1-$2.log" && [ -s "$N/cache/$2.npz" ] \
    || { echo "free186.py collect failed: $L/collect-$1-$2.log"; return 1; }
}
taught_net() { grep -q "SPAN177 teach done" "$L/teach-$1.log" 2>/dev/null && [ -s "$W/nets/$1/reader.pt" ]; }
teach() {  # teach NET: the reader of the device over the states of the net
  local net=$1 N=$W/nets/$1 tables=same device=$DEVICE schools="" caches="" name
  taught_net "$net" && return 0
  for name in $SCHOOLS; do
    schools="$schools $N/states/$name"
    caches="$caches $N/cache/$name.npz"
  done
  while :; do
    OMP_NUM_THREADS=$CORES python3 $R/stage177/span177.py teach --counts "$COUNTS" --school $schools \
      --school-cache $caches --dev "$N/states/alone" --dev-cache "$N/cache/alone.npz" --gold "$W/gold.json" \
      --epochs "$EPOCHS" $TRIAL --device "$device" --tables "$tables" --out "$N/reader.pt" --attend 24 --blind \
      > "$L/teach-$net.log" 2>&1
    taught_net "$net" && return 0
    [ "$device" = cpu ] && return 1
    if [ "$tables" = same ] && grep -qi "out of memory" "$L/teach-$net.log"; then
      say "$net: the card is out of memory, the states are kept in the memory of the machine"
      tables=cpu
    else
      say "$net: the card failed ($(tail -n 1 "$L/teach-$net.log" | cut -c1-120)), the reader is taught on the processor"
      cp "$L/teach-$net.log" "$L/teach-$net.card.log"
      device=cpu
      tables=same
    fi
  done
}
answer() {  # answer NET TEXT
  local N=$W/nets/$1 device
  grep -q "SPAN177 .* reads " "$L/read-$1-$2.log" 2>/dev/null && [ -s "$N/answers/reader.$2.jsonl" ] && return 0
  for device in "$DEVICE" cpu; do
    OMP_NUM_THREADS=$CORES python3 $R/stage177/span177.py read --span "$N/reader.pt" --counts "$COUNTS" \
      --states "$N/states/$2" --cache "$N/cache/$2.npz" --device "$device" --out "$N/answers/reader.$2.jsonl" \
      $PART > "$L/read-$1-$2.log" 2>&1
    grep -q "SPAN177 .* reads " "$L/read-$1-$2.log" && [ -s "$N/answers/reader.$2.jsonl" ] && return 0
    [ "$device" = cpu ] && return 1
    say "$1 on $2: the card failed the reading, it goes on the processor"
  done
  return 1
}
answered() {  # answered NET
  local text
  for text in alone o1 o2; do
    grep -q "SPAN177 .* reads " "$L/read-$1-$text.log" 2>/dev/null && [ -s "$W/nets/$1/answers/reader.$text.jsonl" ] \
      || return 1
  done
}
for net in $NETS; do
  N=$W/nets/$net
  mkdir -p "$N/states" "$N/cache" "$N/answers" || exit 1
  if answered "$net"; then
    say "$net: its answers are there"
    continue
  fi
  t0=$(date +%s)
  if ! taught_net "$net"; then
    # the basis of a net that is wider than the cell, counted once on the first school text
    if ! grep -q "ENC206 basis\|no basis is needed" "$L/basis-$net.log" 2>/dev/null; then
      enc "$net" "$L/basis-$net.log" basis --text "$SCHOOL" --probes "$W/probes/school-1.jsonl" \
        --out "$N/basis.npz" || { echo "the basis failed: $L/basis-$net.log"; exit 1; }
    fi
    for name in $SCHOOLS alone; do
      states "$net" "$name" || exit 1
      collect "$net" "$name" || exit 1
    done
    say "$net: $(grep "ENC206 " "$L/states-$net-alone.log" | sed 's/.*bytes read by //' | cut -c1-150)"
    teach "$net" || { echo "the teaching failed: $L/teach-$net.log"; exit 1; }
  fi
  say "$net: $(grep "teach done" "$L/teach-$net.log" | sed 's/.*SPAN177 //' | cut -c1-110)"
  for name in $SCHOOLS; do
    gone "$N/states/$name" || exit 1
  done
  for name in alone o1 o2; do
    states "$net" "$name" || exit 1
    collect "$net" "$name" || exit 1
    answer "$net" "$name" || { echo "the reading failed: $L/read-$net-$name.log"; exit 1; }
  done
  gone "$N/states" || exit 1
  say "$net: the answers are given, $(( ($(date +%s) - t0) / 60 )) minutes"
done

python3 decide206.py --work "$W" --nets $NETS $SOME || { echo "decide206.py failed"; exit 1; }
say "ladder206 done"
