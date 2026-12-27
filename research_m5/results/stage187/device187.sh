#!/bin/bash
# Stage 187, the notebook colab/device_187.ipynb: the device without pointers made from public files (enwik8,
# enwik9, SQuAD) and a kept cell -- nothing else is taught before the reader, and no pointer is asked anywhere.
#   the texts: the school texts of SQuAD with the questions of a page in a random order (stage145/text145.py,
#     stage151/text151.py, stage153/nohint153.py), every real question alone under its page (stage162/text162.py),
#     under the page a search with no weights found first (stage156/text156.py, stage168/text168.py), under its page
#     edited (stage159/text159.py: as it is, with the answer of another question, with a made-up string);
#   the tables of the library for all the texts in one pass over enwik9 (stage153/tables153.py), the states of the
#     cell on the pages of every text (stage139/prepare139.py, stage144/states144.py);
#   what the reader takes of a text, kept with no pointer (stage186/free186.py collect);
#   the readers (stage177/span177.py teach --blind), on a graphics card if there is one: free is the reader of the
#     device (stages 177 and 179), and on a card deepfree (256 units in two layers), widefree (deepfree that gets
#     256 numbers of a word, not 64) and longfree (widefree taught three times as long); the epoch of each is chosen
#     by the dev half of the questions alone;
#   the answers (span177.py read) and decide187.py: the exact match and F1 by the rules of SQuAD next to the numbers
#     of the processor, and the rules of README.
# MX_ENWIK8, MX_ENWIK9: the two files.  MX_SQUAD: the folder with train-v1.1.json and dev-v1.1.json.  MX_WORK: the
# folder everything is kept in (no spaces in its path).  MX_MEMORY: the memory of enwik8 (stage133/prepare133.py).
# MX_KEEP: the kept cell.  MX_TAKEN: the subjects left out of the school (colab/pointers/taken.jsonl).  MX_TEXTS:
# how many of the four more school texts are made (default 4).  MX_CORES: the cores of the
# machine (default 2).  MX_DEVICE: auto, cuda, cpu (default auto).  MX_READERS: the readers to teach (default: free,
# and deepfree widefree longfree on a card).  MX_SPAN_EPOCHS: the epochs of a reader (default 5).  MX_EDIT=0: the
# edited pages are left out.  MX_QUICK=1: a trial -- the library is 90 MB of enwik9, a reader sees 20 blocks in one
# epoch and answers the dev half only, the edited pages (they hold questions of the test half only) are not read.
# "bash device187.sh texts" makes the texts only, "bash device187.sh states" stops when the cell has read them.
# A step that is done is not done again.  If the card fails a reader, the reader is taught on the processor.
E8=${MX_ENWIK8:?the path of enwik8}
E9=${MX_ENWIK9:?the path of enwik9}
SQUAD=${MX_SQUAD:?the folder with train-v1.1.json and dev-v1.1.json}
W=${MX_WORK:?the folder everything is kept in}
MEM=${MX_MEMORY:?the memory of enwik8 (stage133/prepare133.py)}
KEEP=${MX_KEEP:?the kept cell}
TAKEN=${MX_TAKEN:?the subjects left out of the school}
TEXTS=${MX_TEXTS:-4}
CORES=${MX_CORES:-2}
QUICK=${MX_QUICK:-0}
DEVICE=${MX_DEVICE:-auto}
EPOCHS=${MX_SPAN_EPOCHS:-5}
EDIT=${MX_EDIT:-1}
STOP=${1:-}
case "$W$E8$E9$SQUAD$MEM$KEEP$TAKEN" in *" "*) echo "a path has a space in it"; exit 1;; esac
case "$TEXTS" in 0|1|2|3|4) ;; *) echo "MX_TEXTS is 0..4"; exit 1;; esac
case "$STOP" in ""|texts|states) ;; *) echo "device187.sh [texts|states]"; exit 1;; esac
cd "$(dirname "$0")" || exit 1
R=..
L=$W/logs
T=$W/texts
COUNTS=$W/word-counts.npz
SCHOOL=$W/school/school8
PROBES=$W/school/school-probes.jsonl
mkdir -p "$L" "$W/school" "$T" "$W/states" "$W/probes" "$W/cache" "$W/heads" "$W/answers" || exit 1
for f in "$E8" "$SQUAD/train-v1.1.json" "$SQUAD/dev-v1.1.json" "$TAKEN"; do
  [ -s "$f" ] || { echo "$f is not there"; exit 1; }
done
say() { echo "$(date -u +%H:%M:%S) $*"; }
free_gb() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }  # the memory that can be taken, GB
gone() {  # gone PATH NAME...: a folder of the work folder is removed, when its name begins as one of the names
  python3 -c 'import os, shutil, sys
path, work = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
assert os.path.dirname(path) == work and any(os.path.basename(path).startswith(n) for n in sys.argv[3:]), path
if os.path.isdir(path):
    shutil.rmtree(path)' "$1" "$W" "${@:2}"
}

# 1. the school texts, the questions of every taught page in a random order
grep -q "^school8: " "$L/text145.log" 2>/dev/null || python3 -I $R/stage145/text145.py \
  --train "$SQUAD/train-v1.1.json" --dev "$SQUAD/dev-v1.1.json" --enwik8 "$E8" --taken "$TAKEN" --out "$W/school" \
  > "$L/text145.log" 2>&1 || { echo "text145.py failed: $L/text145.log"; exit 1; }
NUMS=""
if [ "$TEXTS" != 0 ]; then
  grep -q "^more schools: " "$L/text151.log" 2>/dev/null || python3 -I $R/stage151/text151.py \
    --train "$SQUAD/train-v1.1.json" --dev "$SQUAD/dev-v1.1.json" --taken "$TAKEN" --school "$SCHOOL" \
    --probes "$PROBES" --files "$TEXTS" --out "$W/school" > "$L/text151.log" 2>&1 \
    || { echo "text151.py failed: $L/text151.log"; exit 1; }
  NUMS=$(grep -o "^school8-[0-9]*" "$L/text151.log" | sed 's/school8-//')
fi
python3 -I $R/stage153/nohint153.py --school "$W/school" > "$L/nohint153.log" 2>&1 \
  || { echo "nohint153.py failed: $L/nohint153.log"; exit 1; }
say "the school texts: school8 $(for n in $NUMS; do printf 'school8-%s ' "$n"; done)(the questions of a page in a random order)"

# 2. the texts of the test: the question alone under its page, under the page a search found first, under its page
#    edited
grep -q "^alone8: " "$L/text162.log" 2>/dev/null && [ -s "$T/alone8" ] || python3 -I $R/stage162/text162.py \
  --school "$SCHOOL" --probes "$PROBES" --out "$T" > "$L/text162.log" 2>&1 \
  || { echo "text162.py failed: $L/text162.log"; exit 1; }
grep -q "^find8: " "$L/text156.log" 2>/dev/null && [ -s "$T/find8" ] || python3 -I $R/stage156/text156.py \
  --train "$SQUAD/train-v1.1.json" --dev "$SQUAD/dev-v1.1.json" --enwik8 "$E8" --taken "$TAKEN" \
  --probes "$PROBES" --out "$T" > "$L/text156.log" 2>&1 || { echo "text156.py failed: $L/text156.log"; exit 1; }
grep -q "^sole8: " "$L/text168.log" 2>/dev/null && [ -s "$T/sole8" ] || python3 -I $R/stage168/text168.py \
  --find "$T/find8" --probes "$T/find-probes.jsonl" --out "$T" > "$L/text168.log" 2>&1 \
  || { echo "text168.py failed: $L/text168.log"; exit 1; }
DEEDS="alone sole"
if [ "$EDIT" = 1 ]; then
  # text159.py also makes known8 (edited pages of a school text): it is not read here and is removed; edit8 comes
  # before it and does not depend on the school text named
  if ! grep -q "^known8: " "$L/text159.log" 2>/dev/null || ! [ -s "$T/edit8" ]; then
    python3 -I $R/stage159/text159.py --train "$SQUAD/train-v1.1.json" --dev "$SQUAD/dev-v1.1.json" \
      --enwik8 "$E8" --taken "$TAKEN" --probes "$PROBES" --school-probes "$PROBES" --out "$T" \
      > "$L/text159.log" 2>&1 || { echo "text159.py failed: $L/text159.log"; exit 1; }
    python3 -c 'import os, sys
for name in ("known8", "known-probes.jsonl"):
    path = os.path.join(os.path.abspath(sys.argv[1]), name)
    if os.path.isfile(path):
        os.remove(path)' "$T" || exit 1
  fi
  DEEDS="alone sole edit"
else
  say "the edited pages are left out (MX_EDIT=0)"
fi
# the texts of the test must be the texts of the processor, byte for byte (stages 162, 168, 159)
python3 -I -c 'import hashlib, os, sys
KNOWN = dict(alone="b1ecf8451d5c5493945f411c2b8d2f592d495ce5a96ec5100ba4c1abc7165275",
             sole="fe0bb982966461ad63027011c7d187601b7fc3dc42fbbe49cb5251d74f95dfb4",
             edit="49ef5aedcf6e7a598a11756945324aa3e2d4bd57fe49796b21a0a5b58e54b619")
for name in sys.argv[2:]:
    h = hashlib.sha256()
    with open(os.path.join(sys.argv[1], name + "8"), "rb") as fh:
        for block in iter(lambda: fh.read(1 << 24), b""):
            h.update(block)
    assert h.hexdigest() == KNOWN[name], "%s8 came out as %s, not as the text of the processor" % (name, h.hexdigest())' \
  "$T" $DEEDS || { echo "a text of the test is not the text of the processor"; exit 1; }
say "the texts of the test: $DEEDS (byte for byte the texts of the processor)"
[ "$STOP" = texts ] && exit 0

# 3. the tables of the library for all the texts: one pass over enwik9
for f in "$E9" "$MEM/meta.json" "$KEEP"; do
  [ -s "$f" ] || { echo "$f is not there"; exit 1; }
done
if [ "$QUICK" = 1 ]; then
  SIZES="--sizes 90 --last 90"
  FOREIGN=$W/tables/size-00090
else
  SIZES=""
  FOREIGN=$W/tables/size-00900
fi
SCHOOLS="school-1"
for n in $NUMS; do SCHOOLS="$SCHOOLS school-$n"; done
text_of() {  # text_of NAME: the text
  case "$1" in
    school-1) echo "$SCHOOL";;
    school-*) echo "$W/school/school8-${1#school-}";;
    *) echo "$T/${1}8";;
  esac
}
TODO=""
ALSO=""
for name in $SCHOOLS $DEEDS; do
  [ -e "$W/states/$name/done" ] && continue
  TODO="$TODO $name"
  ALSO="$ALSO $(text_of "$name")"
done
build() {  # build ORDER...
  grep -q "library133 done\|library133 stopped" "$L/tables-$1.log" 2>/dev/null && return 0
  OMP_NUM_THREADS=1 python3 $R/stage153/tables153.py --also $ALSO -- --enwik8 "$E8" --enwik9 "$E9" \
    --out "$W/tables" --orders "$@" $SIZES > "$L/tables-$1.log" 2>&1
}
if [ -n "$TODO" ]; then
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
  say "the tables of the library: $(cat "$FOREIGN/bytes.txt") bytes of enwik9 counted"

  # 4. the cell reads every text once
  for name in $TODO; do
    text=$(text_of "$name")
    OMP_NUM_THREADS=$CORES python3 $R/stage139/prepare139.py --text "$text" --enwik8 "$E8" --source "$MEM" \
      --pairs-from "$KEEP" --cache "$W/cache-$name" > "$L/prepare-$name.log" 2>&1 \
      || { echo "prepare139.py failed: $L/prepare-$name.log"; exit 1; }
    OMP_NUM_THREADS=$CORES python3 $R/stage144/states144.py --keep "$KEEP" --out "$W/states/$name" --text "$text" \
      --cache "$W/cache-$name" --foreign "$FOREIGN" --split test > "$L/states-$name.log" 2>&1
    [ -e "$W/states/$name/done" ] || { echo "states144.py failed: $L/states-$name.log"; exit 1; }
    gone "$W/cache-$name" cache-school- cache-alone cache-sole cache-edit || exit 1
    say "$name: $(grep STATES144 "$L/states-$name.log" | sed 's/.*STATES144 //' | cut -c1-110)"
  done
  # the tables are not needed any more
  gone "$W/tables" tables || exit 1
  python3 -c 'import glob, os, sys
for name in glob.glob(os.path.join(sys.argv[1], "tables-*.log")):  # the logs of tables that are not there any more
    os.replace(name, name + ".old")' "$L"
fi
say "the cell has read the texts: $SCHOOLS $DEEDS"
[ "$STOP" = states ] && exit 0

# 5. the word counts of the taught part of enwik8, the answers people gave, the answers of the taught parts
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
probes_of() {  # probes_of TEXT
  case "$1" in
    school-*) echo "$W/probes/$1.jsonl";;
    *) echo "$T/$1-probes.jsonl";;
  esac
}

# 6. what the reader takes of a text, with no pointer: as many texts at a time as the cores and the memory let
collect() {  # collect TEXT
  grep -q "FREE186 collect " "$L/collect-$1.log" 2>/dev/null && [ -s "$W/cache/$1.npz" ] && return 0
  OMP_NUM_THREADS=1 python3 $R/stage186/free186.py collect --prefix --relative --counts "$COUNTS" \
    --states "$W/states/$1" --probes "$(probes_of "$1")" --out "$W/cache/$1.npz" > "$L/collect-$1.log" 2>&1
}
AT=$CORES
[ "$AT" -gt 3 ] && AT=3
FREE=$(free_gb)
[ "$AT" -gt $((FREE / 4)) ] && AT=$((FREE / 4))
[ "$AT" -lt 1 ] && AT=1
PIDS=""
i=0
for name in $SCHOOLS $DEEDS; do
  collect "$name" &
  PIDS="$PIDS $!"
  i=$((i + 1))
  if [ $((i % AT)) = 0 ]; then
    wait $PIDS
    PIDS=""
  fi
done
[ -n "$PIDS" ] && wait $PIDS
for name in $SCHOOLS $DEEDS; do
  grep -q "FREE186 collect " "$L/collect-$name.log" && [ -s "$W/cache/$name.npz" ] \
    || { echo "collect failed: $L/collect-$name.log"; exit 1; }
  say "$(grep "FREE186 collect " "$L/collect-$name.log" | sed 's/.*FREE186 collect //' | cut -c1-170)"
done

# 7. the readers
CARD=0
case "$DEVICE" in
  auto) python3 -c 'import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)' 2>/dev/null && CARD=1;;
  cuda*) CARD=1;;
esac
if [ "$DEVICE" = auto ]; then
  [ "$CARD" = 1 ] && DEVICE=cuda || DEVICE=cpu
fi
if [ -n "${MX_READERS:-}" ]; then
  READERS=$MX_READERS
elif [ "$CARD" = 1 ]; then
  READERS="free deepfree widefree longfree"
else
  READERS="free"
fi
STATES=""
CACHES=""
for name in $SCHOOLS; do
  STATES="$STATES $W/states/$name"
  CACHES="$CACHES $W/cache/$name.npz"
done
TRIAL=""
PART=""
if [ "$QUICK" = 1 ]; then
  TRIAL="--blocks 20"
  EPOCHS=1
  PART="--part dev"
fi
teach() {  # teach NAME: a reader by its name
  local name=$1 shape tables=same device=$DEVICE epochs=$EPOCHS
  case "$name" in
    free) shape="--attend 24 --blind";;
    deepfree) shape="--attend 24 --hidden 256 --layers 2 --blind";;
    widefree) shape="--attend 24 --hidden 256 --layers 2 --kd 256 --blind";;
    longfree) shape="--attend 24 --hidden 256 --layers 2 --kd 256 --blind"; epochs=$((EPOCHS * 3));;
    *) echo "MX_READERS: free, deepfree, widefree, longfree"; return 1;;
  esac
  grep -q "SPAN177 teach done" "$L/teach-$name.log" 2>/dev/null && [ -s "$W/heads/$name.pt" ] && return 0
  while :; do
    OMP_NUM_THREADS=$CORES python3 $R/stage177/span177.py teach --counts "$COUNTS" --school $STATES \
      --school-cache $CACHES --dev "$W/states/alone" --dev-cache "$W/cache/alone.npz" --gold "$W/gold.json" \
      --epochs "$epochs" $TRIAL --device "$device" --tables "$tables" --out "$W/heads/$name.pt" $shape \
      > "$L/teach-$name.log" 2>&1
    grep -q "SPAN177 teach done" "$L/teach-$name.log" && [ -s "$W/heads/$name.pt" ] && return 0
    [ "$device" = cpu ] && return 1
    if [ "$tables" = same ] && grep -qi "out of memory" "$L/teach-$name.log"; then
      # the card is too small for the states of all the texts: they stay in the memory of the machine
      say "$name: the card is out of memory, the states of the cell are kept in the memory of the machine"
      tables=cpu
    else
      say "$name: the card failed ($(tail -n 1 "$L/teach-$name.log" | cut -c1-120)), the reader is taught on the processor"
      cp "$L/teach-$name.log" "$L/teach-$name.card.log"
      device=cpu
      tables=same
    fi
  done
}
for name in $READERS; do
  teach "$name" || { echo "the teaching failed: $L/teach-$name.log"; exit 1; }
  say "$name: $(grep "SPAN177 teach on" "$L/teach-$name.log" | sed 's/.*: a third reader/a reader/' | cut -c1-120)"
  say "$name: $(grep "teach done" "$L/teach-$name.log" | sed 's/.*SPAN177 //' | cut -c1-110)"
done

# 8. the answers of the readers
answer() {  # answer READER TEXT
  local device
  grep -q "SPAN177 .* reads " "$L/read-$1-$2.log" 2>/dev/null && [ -s "$W/answers/$1.$2.jsonl" ] && return 0
  for device in "$DEVICE" cpu; do
    OMP_NUM_THREADS=$CORES python3 $R/stage177/span177.py read --span "$W/heads/$1.pt" --counts "$COUNTS" \
      --states "$W/states/$2" --cache "$W/cache/$2.npz" --device "$device" --out "$W/answers/$1.$2.jsonl" $PART \
      > "$L/read-$1-$2.log" 2>&1
    grep -q "SPAN177 .* reads " "$L/read-$1-$2.log" && return 0
    [ "$device" = cpu ] && return 1
    say "$1 on $2: the card failed the reading, it goes on the processor"
  done
  return 1
}
READ=""
for text in $DEEDS; do
  # the edited pages hold questions of the test half only: a trial does not read them
  [ "$text" = edit ] && [ "$QUICK" = 1 ] && continue
  READ="$READ $text"
done
for name in $READERS; do
  for text in $READ; do
    answer "$name" "$text" || { echo "the reading failed: $L/read-$name-$text.log"; exit 1; }
  done
done
say "the readers have given their answers:$(for name in $READERS; do printf ' %s' "$name"; done) on$READ"

SOME=""
[ "$QUICK" = 1 ] && SOME="--trial"
case " $READ " in *" edit "*) SOME="$SOME --edit $T/edit-probes.jsonl";; esac
python3 decide187.py --data "$W" --keep "$KEEP" --readers $READERS $SOME \
  || { echo "decide187.py failed"; exit 1; }
say "device187 done"
