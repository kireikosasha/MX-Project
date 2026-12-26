#!/bin/bash
# Stage 170: does the device taught on five school texts without the hint of the place (first5 and shuf5 of stage 168)
# follow an edited page?  The texts edit8 and known8 of stage 159 are read again -- the tables of the library, the
# states of the cell -- by two devices: the ready one (whole-6 and five), which must repeat stage 159, and the new
# one.  Nothing is taught.  The steps can be repeated: what is done is not done again.
#
#   MX_ENWIK8   the path of enwik8
#   MX_ENWIK9   the path of enwik9
#   MX_MEMORY   the memory of the 90 MB of enwik8 (cache-standard of stage 114)
#   MX_DISK     the free megabytes the run asks for at its start (default 5500)
E8=${MX_ENWIK8:?the path of enwik8}
E9=${MX_ENWIK9:?the path of enwik9}
MEM=${MX_MEMORY:?the memory of enwik8}
DISK=${MX_DISK:-5500}
cd "$(dirname "$0")" || exit 1
R=..
M5=../..
KEEP=$M5/colab/cells/enwik8__rotate124-foreign-s256-depth2-dm-256-e33.keep
OLD=$R/stage159/data
HEADS=$R/stage168/data/heads
COUNTS=$R/stage146/data/word-counts.npz
DATA=data
LOGS=logs
FOREIGN=$DATA/tables/size-00900
for f in "$E8" "$E9" "$MEM/meta.json" "$KEEP" "$M5/colab/pointers/whole-6.pt" "$M5/colab/pointers/five.pt" \
         "$HEADS/first5.pt" "$HEADS/shuf5.pt" "$COUNTS" "$OLD/edit8" "$OLD/known8" "$OLD/edit-probes.jsonl" \
         "$OLD/known-probes.jsonl" "$R/stage159/logs/text159.log"; do
  [ -s "$f" ] || { echo "$f is not there"; exit 1; }
done
mkdir -p $DATA/ll $DATA/states $LOGS || exit 1
say() { echo "$(date -u +%H:%M:%S) $*"; }
free_gb() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }

# the texts are the texts of stage 159, byte for byte
for text in edit known; do
  want=$(grep "^${text}8: " $R/stage159/logs/text159.log | grep -o "sha256 [0-9a-f]*" | cut -d" " -f2)
  have=$(sha256sum "$OLD/${text}8" | cut -d" " -f1)
  [ -n "$want" ] && [ "$want" = "$have" ] || { echo "${text}8 is not the text of stage 159"; exit 1; }
done
say "the texts are the texts of stage 159"

if ! [ -e $DATA/states/edit/done ] || ! [ -e $DATA/states/known/done ]; then
  free=$(df -BM --output=avail . | tail -1 | tr -dc 0-9)
  [ "$free" -ge "$DISK" ] || { echo "the disk has $free MB free, the run asks for $DISK"; exit 1; }
  build() {  # build ORDER...
    grep -q "library133 done\|library133 stopped" $LOGS/tables-$1.log 2>/dev/null && return 0
    OMP_NUM_THREADS=1 python3 $R/stage153/tables153.py --also $OLD/edit8 $OLD/known8 -- --enwik8 "$E8" --enwik9 "$E9" \
      --out $DATA/tables --orders "$@" > $LOGS/tables-$1.log 2>&1
  }
  if ! [ -e $DATA/tables/done ]; then
    if [ "$(free_gb)" -ge 13 ]; then  # three processes: a process takes about 4 GB of memory with two texts
      build 32 24 16 &
      p1=$!
      build 12 &
      p2=$!
      build 8 &
      p3=$!
      wait $p1 $p2 $p3
      GROUPS_OF="32 12 8"
    else
      build 32 24 16
      build 12 8
      GROUPS_OF="32 12"
    fi
    for g in $GROUPS_OF; do
      grep -q "library133 done\|library133 stopped" $LOGS/tables-$g.log || { echo "the tables failed: $LOGS/tables-$g.log"; exit 1; }
    done
    for k in 8 12 16 24 32; do
      [ -s $FOREIGN/order-$k.pair.npy ] || { echo "no table of order $k in $FOREIGN"; exit 1; }
    done
    touch $DATA/tables/done
  fi
  say "the tables of the library: $(cat $FOREIGN/bytes.txt) bytes of enwik9 counted, $(du -sm $DATA/tables | cut -f1) MB"
  for text in edit known; do
    [ -e $DATA/states/$text/done ] && continue
    OMP_NUM_THREADS=4 python3 $R/stage139/prepare139.py --text $OLD/${text}8 --enwik8 "$E8" --source "$MEM" \
      --pairs-from "$KEEP" --cache $DATA/cache-$text > $LOGS/prepare-$text.log 2>&1 \
      || { echo "prepare139.py failed: $LOGS/prepare-$text.log"; exit 1; }
    OMP_NUM_THREADS=4 python3 $R/stage144/states144.py --keep "$KEEP" --out $DATA/states/$text --text $OLD/${text}8 \
      --cache $DATA/cache-$text --foreign $FOREIGN --split test > $LOGS/states-$text.log 2>&1
    [ -e $DATA/states/$text/done ] || { echo "states144.py failed: $LOGS/states-$text.log"; exit 1; }
    python3 -c 'import os, shutil, sys
path = os.path.abspath(sys.argv[1])
assert os.path.basename(path) in ("cache-edit", "cache-known") and os.path.isdir(path)
shutil.rmtree(path)' $DATA/cache-$text
    say "the states of the cell are kept: $(grep STATES144 $LOGS/states-$text.log | cut -c1-120)"
  done
  # the tables are not needed any more: the disk is short
  python3 -c 'import os, shutil, sys
path = os.path.abspath(sys.argv[1])
assert path.endswith("/stage170/data/tables") and os.path.isdir(path)
shutil.rmtree(path)' $DATA/tables
fi

read2() {  # read2 NAME FIRST AGAIN TEXT
  grep -q "POINT148 .* reads " $LOGS/read-$1-$4.log 2>/dev/null && [ -s $DATA/ll/$1.$4.npy ] && return 0
  OMP_NUM_THREADS=1 python3 $R/stage148/point148.py read --first "$2" --again "$3" --counts $COUNTS \
    --states $DATA/states/$4 --out $DATA/ll/$1.$4.npy > $LOGS/read-$1-$4.log 2>&1
  grep -q "POINT148 .* reads " $LOGS/read-$1-$4.log
}
OLD1=$M5/colab/pointers/whole-6.pt
OLD2=$M5/colab/pointers/five.pt
if [ "$(free_gb)" -ge 12 ]; then
  read2 five $OLD1 $OLD2 edit &
  r1=$!
  read2 five $OLD1 $OLD2 known &
  r2=$!
  read2 shuf5 $HEADS/first5.pt $HEADS/shuf5.pt edit &
  r3=$!
  read2 shuf5 $HEADS/first5.pt $HEADS/shuf5.pt known &
  r4=$!
  wait $r1 $r2 $r3 $r4 || true
else
  for text in edit known; do
    read2 five $OLD1 $OLD2 $text
    read2 shuf5 $HEADS/first5.pt $HEADS/shuf5.pt $text
  done
fi
for name in five shuf5; do
  for text in edit known; do
    [ -s $DATA/ll/$name.$text.npy ] || { echo "the reading of $text by $name failed: $LOGS/read-$name-$text.log"; exit 1; }
  done
done
say "both texts are read by both devices"

OMP_NUM_THREADS=4 python3 decide170.py > $LOGS/decision.txt 2> $LOGS/decision.err \
  || { echo "decide170.py failed: $LOGS/decision.err"; exit 1; }
cat $LOGS/decision.txt
say "run170 done"
