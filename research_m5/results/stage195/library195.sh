#!/bin/bash
# Stage 195, the notebook colab/library_195.ipynb: the device of stage 182 made from public files (enwik8, enwik9,
# SQuAD) and a kept cell -- a library that is read once.
#   the questions: the school texts of SQuAD (stage145/text145.py, stage151/text151.py, stage153/nohint153.py) and
#     every real question alone under its page (stage162/text162.py) are made only to take the questions from; the
#     cell does not read them.  The questions stand apart from every page in one text (stage181/text181.py: apart8);
#   the library: every paragraph of SQuAD is a page with no question under it (stage182/lib182.py: lib8-1 ...), and
#     a search with no weights finds pages for every question -- by the words alone (lib182.py, stage 156) and by the
#     words, the pieces of the words and the pairs of words (found195.py, the law of stage 193);
#   the tables of the library of the cell in one pass over enwik9 (stage153/tables153.py); the cell reads the pages
#     once and the questions once (stage139/prepare139.py, stage144/states144.py);
#   the readers over a question and the pages found for it (stage182/pair182.py teach), on a graphics card if there
#     is one: pair is the reader of stage 182 (the pages of the words alone, three pages, four epochs); on a card
#     seek (the pages of the new search in the school and in the test, taught longer) and deep (seek with 256 units
#     in two layers that gets 256 numbers of a word); the epoch of each is chosen by the dev half;
#   the answers from the first 1, 3, 5, 10 pages found and from the page of the question alone (pair182.py read) and
#     decide195.py: the exact match and F1 by the rules of SQuAD next to the numbers of the processor, the rules.
# MX_ENWIK8, MX_ENWIK9: the two files.  MX_SQUAD: the folder with train-v1.1.json and dev-v1.1.json.  MX_WORK: the
# folder everything is kept in (no spaces in its path).  MX_MEMORY: the memory of enwik8 (stage133/prepare133.py).
# MX_KEEP: the kept cell.  MX_TAKEN: the subjects left out of the school (colab/pointers/taken.jsonl).  MX_CORES:
# the cores of the machine (default 2).  MX_DEVICE: auto, cuda, cpu (default auto).  MX_READERS: the readers to
# teach (default: pair, and seek deep on a card).  MX_PAIR_EPOCHS: the epochs of pair (default 4).  MX_LONG_EPOCHS:
# the epochs of seek and deep (default 8).  MX_QUICK=1: a trial -- the library of the cell is 90 MB of enwik9, a
# reader sees a two-hundredth of the questions of the schools in one epoch and answers the dev half only.
# "bash library195.sh texts" makes the texts and the lists of pages only, "bash library195.sh states" stops when the
# cell has read them.  A step that is done is not done again.  If the card fails a reader, the reader is taught on
# the processor.
E8=${MX_ENWIK8:?the path of enwik8}
E9=${MX_ENWIK9:?the path of enwik9}
SQUAD=${MX_SQUAD:?the folder with train-v1.1.json and dev-v1.1.json}
W=${MX_WORK:?the folder everything is kept in}
MEM=${MX_MEMORY:?the memory of enwik8 (stage133/prepare133.py)}
KEEP=${MX_KEEP:?the kept cell}
TAKEN=${MX_TAKEN:?the subjects left out of the school}
CORES=${MX_CORES:-2}
QUICK=${MX_QUICK:-0}
DEVICE=${MX_DEVICE:-auto}
EPOCHS=${MX_PAIR_EPOCHS:-4}
LONG=${MX_LONG_EPOCHS:-8}
STOP=${1:-}
case "$W$E8$E9$SQUAD$MEM$KEEP$TAKEN" in *" "*) echo "a path has a space in it"; exit 1;; esac
case "$STOP" in ""|texts|states) ;; *) echo "library195.sh [texts|states]"; exit 1;; esac
cd "$(dirname "$0")" || exit 1
R=..
L=$W/logs
T=$W/texts
COUNTS=$W/word-counts.npz
SCHOOL=$W/school/school8
PROBES=$W/school/school-probes.jsonl
mkdir -p "$L" "$W/school" "$T" "$W/states" "$W/probes" "$W/apart" "$W/lib" "$W/heads" "$W/answers" || exit 1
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
same() {  # same FILE DIGEST WHAT: the file must be the file of the processor
  python3 -I -c 'import hashlib, sys
h = hashlib.sha256()
with open(sys.argv[1], "rb") as fh:
    for block in iter(lambda: fh.read(1 << 24), b""):
        h.update(block)
assert h.hexdigest() == sys.argv[2], "%s came out as %s, not as on the processor" % (sys.argv[3], h.hexdigest())' "$@"
}

# 1. the questions: the school texts (the questions of every taught page in a random order) and the questions of the
#    test alone under their pages; the cell reads none of these texts
grep -q "^school8: " "$L/text145.log" 2>/dev/null || python3 -I $R/stage145/text145.py \
  --train "$SQUAD/train-v1.1.json" --dev "$SQUAD/dev-v1.1.json" --enwik8 "$E8" --taken "$TAKEN" --out "$W/school" \
  > "$L/text145.log" 2>&1 || { echo "text145.py failed: $L/text145.log"; exit 1; }
grep -q "^more schools: " "$L/text151.log" 2>/dev/null || python3 -I $R/stage151/text151.py \
  --train "$SQUAD/train-v1.1.json" --dev "$SQUAD/dev-v1.1.json" --taken "$TAKEN" --school "$SCHOOL" \
  --probes "$PROBES" --files 4 --out "$W/school" > "$L/text151.log" 2>&1 \
  || { echo "text151.py failed: $L/text151.log"; exit 1; }
NUMS=$(grep -o "^school8-[0-9]*" "$L/text151.log" | sed 's/school8-//')
python3 -I $R/stage153/nohint153.py --school "$W/school" > "$L/nohint153.log" 2>&1 \
  || { echo "nohint153.py failed: $L/nohint153.log"; exit 1; }
grep -q "^alone8: " "$L/text162.log" 2>/dev/null && [ -s "$T/alone8" ] || python3 -I $R/stage162/text162.py \
  --school "$SCHOOL" --probes "$PROBES" --out "$T" > "$L/text162.log" 2>&1 \
  || { echo "text162.py failed: $L/text162.log"; exit 1; }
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
FROM="--text t1 $SCHOOL $W/probes/school-1.jsonl"
for n in $NUMS; do
  taught "school-$n" "$W/school/school-probes-$n.jsonl" || { echo "the probes of the school text $n failed"; exit 1; }
  FROM="$FROM --text t$n $W/school/school8-$n $W/probes/school-$n.jsonl"
done

# 2. the questions apart from every page: one text the cell reads once
grep -q "^apart8: " "$L/text181.log" 2>/dev/null && [ -s "$W/apart/apart8" ] || python3 -I $R/stage181/text181.py \
  --enwik8 "$E8" $FROM --text alone "$T/alone8" "$T/alone-probes.jsonl" --out "$W/apart" > "$L/text181.log" 2>&1 \
  || { echo "text181.py failed: $L/text181.log"; exit 1; }
same "$W/apart/apart8" 4dc956909ab33be31bf70764780a8c193fc6a997cbf76076534ceef9f0fb3a94 "the text of the questions" \
  || { echo "the text of the questions is not the text of the processor"; exit 1; }
say "the questions: $(grep "^apart8: " "$L/text181.log" | sed 's/.*sha256 [0-9a-f]*; //' | cut -c1-90) (byte for byte the text of the processor)"

# 3. the library: every paragraph of SQuAD is a page; what the search over the words alone finds for every question
if ! grep -q "^the test half: \|^the dev half: " "$L/lib182.log" 2>/dev/null || ! [ -s "$W/lib/found.jsonl" ] \
    || ! [ -s "$W/lib/lib-pages.jsonl" ]; then
  python3 -I $R/stage182/lib182.py --train "$SQUAD/train-v1.1.json" --dev "$SQUAD/dev-v1.1.json" --taken "$TAKEN" \
    --enwik8 "$E8" --questions "$W/apart/apart-probes.jsonl" --out "$W/lib" --teach 3 --find 10 \
    > "$L/lib182.log" 2>&1 || { echo "lib182.py failed: $L/lib182.log"; exit 1; }
fi
same "$W/lib/lib-pages.jsonl" 7301ba29c050c948842954282d812d9a300f1ad033c63bfae591a7ac9c6b2864 "the list of pages" \
  && same "$W/lib/found.jsonl" 2d91d0bf4a3d8fbaa7456ac0582b82925b73be87d0895567338ceb6d03d1b58d "what the search found" \
  || { echo "the library is not the library of the processor"; exit 1; }
TEXTS=$(python3 -c 'import json, sys
print(max(json.loads(l)["text"] for l in open(sys.argv[1])))' "$W/lib/lib-pages.jsonl") || exit 1
say "$(grep "^the library: " "$L/lib182.log" | sed 's/ ([0-9]* s)$//' | cut -c1-200) (the pages and what the search over the words finds: as on the processor)"

# 4. the pages by the new search: the words, the pieces of the words, the pairs of words
SAY=""
[ "$QUICK" = 1 ] && SAY="--say dev"
grep -q "^FOUND195 done" "$L/found195.log" 2>/dev/null && [ -s "$W/lib/found-seek.jsonl" ] || python3 -I found195.py \
  --train "$SQUAD/train-v1.1.json" --dev "$SQUAD/dev-v1.1.json" --taken "$TAKEN" --pages "$W/lib/lib-pages.jsonl" \
  --found "$W/lib/found.jsonl" --out "$W/lib/found-seek.jsonl" --numbers "$W/found.json" $SAY \
  > "$L/found195.log" 2>&1 || { echo "found195.py failed: $L/found195.log"; exit 1; }
python3 -I -c 'import json, sys
n = json.load(open(sys.argv[1]))
assert n["halves"] == sys.argv[2], "the new search found other pages than on the processor: %s" % n["halves"]' \
  "$W/found.json" 5b9e627867e5e26150f5a53821c0ed4af6a674578dceeddab2c8ee74c1c91412 \
  || { echo "the pages of the new search are not the pages of the processor"; exit 1; }
say "the new search: $(grep "^seek, the dev half" "$L/found195.log" | sed 's/^seek, //; s/ ([0-9]* s)$//' | cut -c1-170) (the pages of the two halves: as on the processor)"
[ "$STOP" = texts ] && exit 0

# 5. the tables of the library of the cell for the texts it reads: one pass over enwik9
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
READS="apart"
LIBS=""
for k in $(seq 1 "$TEXTS"); do
  READS="$READS lib-$k"
  LIBS="$LIBS $W/states/lib-$k"
done
text_of() {  # text_of NAME: the text
  case "$1" in
    apart) echo "$W/apart/apart8";;
    *) echo "$W/lib/lib8-${1#lib-}";;
  esac
}
TODO=""
ALSO=""
for name in $READS; do
  [ -e "$W/states/$name/done" ] && continue
  [ -s "$(text_of "$name")" ] || { echo "$(text_of "$name") is not there"; exit 1; }
  TODO="$TODO $name"
  ALSO="$ALSO $(text_of "$name")"
done
build() {  # build ORDER...
  grep -q "library133 done\|library133 stopped" "$L/tables-$1.log" 2>/dev/null && return 0
  OMP_NUM_THREADS=1 python3 $R/stage153/tables153.py --also $ALSO -- --enwik8 "$E8" --enwik9 "$E9" \
    --out "$W/tables" --orders "$@" $SIZES > "$L/tables-$1.log" 2>&1
}
if [ -n "$TODO" ]; then
  T0=$(date +%s)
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
  T1=$(date +%s)
  say "the tables of the cell: $(cat "$FOREIGN/bytes.txt") bytes of enwik9 counted"

  # 6. the cell reads the questions once and every text of the library once
  for name in $TODO; do
    text=$(text_of "$name")
    OMP_NUM_THREADS=$CORES python3 $R/stage139/prepare139.py --text "$text" --enwik8 "$E8" --source "$MEM" \
      --pairs-from "$KEEP" --cache "$W/cache-$name" > "$L/prepare-$name.log" 2>&1 \
      || { echo "prepare139.py failed: $L/prepare-$name.log"; exit 1; }
    OMP_NUM_THREADS=$CORES python3 $R/stage144/states144.py --keep "$KEEP" --out "$W/states/$name" --text "$text" \
      --cache "$W/cache-$name" --foreign "$FOREIGN" --split test > "$L/states-$name.log" 2>&1
    [ -e "$W/states/$name/done" ] || { echo "states144.py failed: $L/states-$name.log"; exit 1; }
    gone "$W/cache-$name" cache-apart cache-lib- || exit 1
    say "$name: $(grep STATES144 "$L/states-$name.log" | sed 's/.*STATES144 //' | cut -c1-110)"
  done
  # the tables are not needed any more
  gone "$W/tables" tables || exit 1
  python3 -c 'import glob, os, sys
for name in glob.glob(os.path.join(sys.argv[1], "tables-*.log")):  # the logs of tables that are not there any more
    os.replace(name, name + ".old")' "$L"
  echo "$(( (T1 - T0) / 60 )) $(( ($(date +%s) - T1) / 60 ))" > "$L/minutes.txt"
fi
say "the cell has read the questions and the library, once: $READS ($(du -sm "$W/states" | cut -f1) MB of states)"
[ "$STOP" = states ] && exit 0

# 7. the word counts of the taught part of enwik8 and the answers people gave
[ -s "$COUNTS" ] || python3 $R/stage146/point146.py counts --enwik8 "$E8" --out "$COUNTS" > "$L/counts.log" 2>&1 \
  || { echo "the word counts failed: $L/counts.log"; exit 1; }
grep -q "^gold175: " "$L/gold.log" 2>/dev/null && [ -s "$W/gold.json" ] || python3 -I $R/stage175/gold175.py \
  --dev "$SQUAD/dev-v1.1.json" --out "$W/gold.json" > "$L/gold.log" 2>&1 || { echo "gold175.py failed: $L/gold.log"; exit 1; }

# 8. the readers over a question and the pages found for it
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
  READERS="pair seek deep"
else
  READERS="pair"
fi
TRIAL=""
PART=""
if [ "$QUICK" = 1 ]; then
  TRIAL="--share 0.005"
  EPOCHS=1
  LONG=1
  PART="--part dev"
fi
common() {  # common LIST DEVICE TABLES: what teach and read both get; LIST: words, seek
  local found=$W/lib/found.jsonl
  [ "$1" = seek ] && found=$W/lib/found-seek.jsonl
  echo --lib $LIBS --pages "$W/lib/lib-pages.jsonl" --found "$found" --apart "$W/states/apart" \
    --apart-probes "$W/apart/apart-probes.jsonl" --counts "$COUNTS" --device "$2" --tables "$3"
}
list_of() {  # list_of READER: the search its school is found by
  case "$1" in
    pair) echo words;;
    *) echo seek;;
  esac
}
teach() {  # teach NAME: a reader by its name
  local name=$1 shape tables=same device=$DEVICE epochs=$LONG
  case "$name" in
    pair) shape=""; epochs=$EPOCHS;;
    seek) shape="";;
    deep) shape="--hidden 256 --layers 2 --kd 256";;
    *) echo "MX_READERS: pair, seek, deep"; return 1;;
  esac
  grep -q "PAIR182 teach done" "$L/teach-$name.log" 2>/dev/null && [ -s "$W/heads/$name.pt" ] && return 0
  while :; do
    OMP_NUM_THREADS=$CORES python3 $R/stage182/pair182.py teach $(common "$(list_of "$name")" "$device" "$tables") \
      --gold "$W/gold.json" --many 3 --epochs "$epochs" $TRIAL $shape --out "$W/heads/$name.pt" \
      > "$L/teach-$name.log" 2>&1
    grep -q "PAIR182 teach done" "$L/teach-$name.log" && [ -s "$W/heads/$name.pt" ] && return 0
    [ "$device" = cpu ] && return 1
    if [ "$tables" = same ] && grep -qi "out of memory" "$L/teach-$name.log"; then
      # the card is too small for the states of the library: they stay in the memory of the machine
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
  say "$name: $(grep "PAIR182 teach on" "$L/teach-$name.log" | sed 's/.*: a reader of/a reader of/' | cut -c1-130)"
  say "$name: $(grep "teach done" "$L/teach-$name.log" | sed 's/.*PAIR182 //' | cut -c1-110)"
done

# 9. the answers: from the first 1, 3, 5, 10 pages found and from the page of the question alone
answer() {  # answer READER LIST
  local device tables
  grep -q "PAIR182 .* reads " "$L/read-$1-$2.log" 2>/dev/null && [ -s "$W/answers/$1.$2.jsonl" ] && return 0
  for device in "$DEVICE" cpu; do
    for tables in same cpu; do
      OMP_NUM_THREADS=$CORES python3 $R/stage182/pair182.py read --pair "$W/heads/$1.pt" \
        $(common "$2" "$device" "$tables") --many 1 3 5 10 --out "$W/answers/$1.$2.jsonl" $PART \
        > "$L/read-$1-$2.log" 2>&1
      grep -q "PAIR182 .* reads " "$L/read-$1-$2.log" && return 0
      [ "$device" = cpu ] && return 1
    done
    say "$1 with the pages of $2: the card failed the reading, it goes on the processor"
  done
  return 1
}
for name in $READERS; do
  LISTS=seek
  [ "$name" = pair ] && LISTS="words seek"
  for list in $LISTS; do
    answer "$name" "$list" || { echo "the reading failed: $L/read-$name-$list.log"; exit 1; }
  done
done
say "the readers have given their answers:$(for name in $READERS; do printf ' %s' "$name"; done)"

SOME=""
[ "$QUICK" = 1 ] && SOME="--trial"
python3 decide195.py --data "$W" --keep "$KEEP" --readers $READERS $SOME \
  || { echo "decide195.py failed"; exit 1; }
say "library195 done"
