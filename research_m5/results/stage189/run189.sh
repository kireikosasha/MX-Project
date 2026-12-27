#!/bin/bash
# Stage 189, the measure: what does the reader lose when the library at the reading of a page is 90 MB of enwik9 in
# the place of 900 MB?  The two texts of the test (alone8 of stage 162, sole8 of stage 168) are read by the frozen
# cell once more, with the tables of the library counted on the first 90 MB only; what the reader takes of a text is
# kept with no pointer (stage186/free186.py); the reader blind of stage 177, not taught again, gives a run of words
# of the page.  decide189.py scores the answers next to those of stage 177 and reads the rule of README.  Nothing is
# taught.  The steps can be repeated.
#
#   MX_ENWIK8, MX_ENWIK9   the paths of enwik8 and enwik9
#   MX_MEMORY              the memory of the 90 MB of enwik8 (cache-standard of stage 114)
#   MX_DISK                the free megabytes the run asks for at its start (default 6500)
#   MX_SMALL=1             a trial: the tables, the states and what the reader takes are made as in the run and
#                          stay for it; the reader answers the dev half only, in data-small and logs-small; no rule
E8=${MX_ENWIK8:?the path of enwik8}
E9=${MX_ENWIK9:?the path of enwik9}
MEM=${MX_MEMORY:?the memory of enwik8}
DISK=${MX_DISK:-6500}
cd "$(dirname "$0")" || exit 1
R=..
M5=../..
KEEP=$M5/colab/cells/enwik8__rotate124-foreign-s256-depth2-dm-256-e33.keep
COUNTS=$R/stage146/data/word-counts.npz
BLIND=$R/stage177/data/heads/blind.pt
GOLD=$R/stage175/data/gold.json
BEFORE=$R/stage177/data/answers
DATA=data
LOGS=logs
FOREIGN=$DATA/tables/size-00090
if [ "${MX_SMALL:-0}" = 1 ]; then
  SDATA=data-small; SLOGS=logs-small; PART="--part dev"; TRIAL="--trial"
else
  SDATA=data; SLOGS=logs; PART=""; TRIAL=""
fi
text_of() { case "$1" in alone) echo $R/stage162/data/alone8;; sole) echo $R/stage168/data/sole/sole8;; esac; }
probes_of() { case "$1" in alone) echo $R/stage162/data/alone-probes.jsonl;; sole) echo $R/stage168/data/sole/sole-probes.jsonl;; esac; }
sha_of() { case "$1" in
  alone) echo b1ecf8451d5c5493945f411c2b8d2f592d495ce5a96ec5100ba4c1abc7165275;;
  sole) echo fe0bb982966461ad63027011c7d187601b7fc3dc42fbbe49cb5251d74f95dfb4;;
esac; }
for f in "$E8" "$E9" "$MEM/meta.json" "$KEEP" "$COUNTS" "$BLIND" "$GOLD" "$BEFORE/blind.alone.jsonl" \
         "$BEFORE/blind.sole.jsonl" "$(text_of alone)" "$(probes_of alone)" "$(text_of sole)" "$(probes_of sole)" \
         "$R/stage186/logs/check-agree.log"; do
  [ -s "$f" ] || { echo "$f is not there"; exit 1; }
done
grep -q "FREE186 agree: the same answer at" $R/stage186/logs/check-agree.log \
  || { echo "the check of the collect without pointers (stage 186) has not passed"; exit 1; }
for name in alone sole; do
  [ "$(sha256sum "$(text_of $name)" | cut -d" " -f1)" = "$(sha_of $name)" ] \
    || { echo "${name}8 is not the text of the processor"; exit 1; }
done
mkdir -p $DATA/states $DATA/cache $SDATA/answers $LOGS $SLOGS || exit 1
say() { echo "$(date -u +%H:%M:%S) $*"; }
free_gb() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }
gone() {  # gone PATH TAIL...: a folder or a file of this stage is removed, when its path ends as one of the tails
  python3 -c 'import os, shutil, sys
path = os.path.abspath(sys.argv[1])
assert "/stage189/" in path and any(path.endswith(tail) for tail in sys.argv[2:]), path
if os.path.isdir(path):
    shutil.rmtree(path)
elif os.path.exists(path):
    os.remove(path)' "$@"
}
say "the texts are the texts of the processor"

build() {  # build ORDER...: the tables of the small library for the two texts
  grep -q "library133 done\|library133 stopped" $LOGS/tables-$1.log 2>/dev/null && return 0
  OMP_NUM_THREADS=1 python3 $R/stage153/tables153.py --also "$(text_of alone)" "$(text_of sole)" -- --enwik8 "$E8" \
    --enwik9 "$E9" --out $DATA/tables --orders "$@" --sizes 90 --last 90 > $LOGS/tables-$1.log 2>&1
}
if ! [ -e $DATA/states/alone/done ] || ! [ -e $DATA/states/sole/done ]; then
  free=$(df -BM --output=avail . | tail -1 | tr -dc 0-9)
  [ "$free" -ge "$DISK" ] || { echo "the disk has $free MB free, the run asks for $DISK"; exit 1; }
  if ! [ -e $DATA/tables/done ]; then
    if [ "$(free_gb)" -ge 12 ]; then
      build 32 24 16 &
      p1=$!
      build 12 &
      p2=$!
      build 8 &
      p3=$!
      wait $p1 $p2 $p3
    fi
    build 32 24 16
    build 12
    build 8
    for g in 32 12 8; do
      grep -q "library133 done\|library133 stopped" $LOGS/tables-$g.log || { echo "the tables failed: $LOGS/tables-$g.log"; exit 1; }
    done
    for k in 8 12 16 24 32; do
      [ -s $FOREIGN/order-$k.pair.npy ] || { echo "no table of order $k in $FOREIGN"; exit 1; }
    done
    touch $DATA/tables/done
    say "the tables of the small library: $(cat $FOREIGN/bytes.txt) bytes of enwik9 counted, $(du -sm $DATA/tables | cut -f1) MB"
  fi
  for name in alone sole; do
    [ -e $DATA/states/$name/done ] && continue
    OMP_NUM_THREADS=4 python3 $R/stage139/prepare139.py --text "$(text_of $name)" --enwik8 "$E8" --source "$MEM" \
      --pairs-from "$KEEP" --cache $DATA/cache-$name > $LOGS/prepare-$name.log 2>&1 \
      || { echo "prepare139.py failed: $LOGS/prepare-$name.log"; exit 1; }
    OMP_NUM_THREADS=4 python3 $R/stage144/states144.py --keep "$KEEP" --out $DATA/states/$name \
      --text "$(text_of $name)" --cache $DATA/cache-$name --foreign $FOREIGN --split test > $LOGS/states-$name.log 2>&1
    [ -e $DATA/states/$name/done ] || { echo "states144.py failed: $LOGS/states-$name.log"; exit 1; }
    gone $DATA/cache-$name /data/cache-$name || exit 1
    say "the states of the cell are kept: $(grep STATES144 $LOGS/states-$name.log | cut -c1-130)"
  done
  gone $DATA/tables /data/tables || exit 1
fi

for name in alone sole; do
  grep -q "FREE186 collect " $LOGS/collect-$name.log 2>/dev/null && [ -s $DATA/cache/$name.npz ] && continue
  OMP_NUM_THREADS=2 python3 $R/stage186/free186.py collect --prefix --relative --counts $COUNTS \
    --states $DATA/states/$name --probes "$(probes_of $name)" --out $DATA/cache/$name.npz > $LOGS/collect-$name.log 2>&1
  grep -q "FREE186 collect " $LOGS/collect-$name.log && [ -s $DATA/cache/$name.npz ] \
    || { echo "free186.py collect failed: $LOGS/collect-$name.log"; exit 1; }
  say "$(grep "FREE186 collect " $LOGS/collect-$name.log | cut -c1-220)"
done

for name in alone sole; do
  grep -q "SPAN177 blind.pt reads " $SLOGS/read-$name.log 2>/dev/null && [ -s $SDATA/answers/blind.$name.jsonl ] && continue
  OMP_NUM_THREADS=4 python3 $R/stage177/span177.py read --span $BLIND --counts $COUNTS --states $DATA/states/$name \
    --cache $DATA/cache/$name.npz --device cpu --out $SDATA/answers/blind.$name.jsonl $PART > $SLOGS/read-$name.log 2>&1
  grep -q "SPAN177 blind.pt reads " $SLOGS/read-$name.log && [ -s $SDATA/answers/blind.$name.jsonl ] \
    || { echo "the reading failed: $SLOGS/read-$name.log"; exit 1; }
  say "$(grep "SPAN177 blind.pt reads " $SLOGS/read-$name.log | cut -c1-230)"
done

python3 decide189.py --answers $SDATA/answers --before $BEFORE --gold $GOLD $TRIAL \
  > $SLOGS/decision.txt 2> $SLOGS/decision.err || { echo "decide189.py failed: $SLOGS/decision.err"; exit 1; }
cat $SLOGS/decision.txt
if [ "${MX_SMALL:-0}" = 1 ]; then
  say "run189 small done"
else
  say "run189 done"
fi
