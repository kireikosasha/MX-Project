#!/bin/bash
# Stage 188: questions of other people -- does the device taught on SQuAD read the questions of five other sets?
# text188.py puts the questions of the MRQA development sets (RelationExtraction, NaturalQuestionsShort, DROP,
# HotpotQA, BioASQ) alone under their paragraphs into two texts; the frozen cell reads them once; what the reader
# takes of a text is kept with no pointer (stage186/free186.py); the reader blind of stage 177 gives a run of words
# of the page; the reference (GPT-2 small of stage 165) writes its answer by itself as in stage 176.  decide188.py
# scores the answers by the rules of SQuAD and reads the rules of README.  Nothing is taught.  The steps can be
# repeated.
#
#   MX_ENWIK8, MX_ENWIK9   the paths of enwik8 and enwik9
#   MX_MEMORY              the memory of the 90 MB of enwik8 (cache-standard of stage 114)
#   MX_SETS                the folder with the development sets of MRQA (NAME.jsonl.gz)
#   MX_GPTPY, MX_GPT       a python with transformers and the folder that holds gpt2
#   MX_DISK                the free megabytes the run asks for at its start (default 7000)
#   MX_SMALL=1             a trial: the texts, the tables, the states and what the reader takes are made as in the
#                          run and stay for it; the device answers the dev part only and the reference writes its
#                          first twenty answers of the dev part of a text, in data-small and logs-small; no rule
E8=${MX_ENWIK8:?the path of enwik8}
E9=${MX_ENWIK9:?the path of enwik9}
MEM=${MX_MEMORY:?the memory of enwik8}
SETS=${MX_SETS:?the folder with the development sets of MRQA}
GPTPY=${MX_GPTPY:?a python with transformers}
GPT=${MX_GPT:?the folder that holds gpt2}
DISK=${MX_DISK:-7000}
cd "$(dirname "$0")" || exit 1
R=..
M5=../..
KEEP=$M5/colab/cells/enwik8__rotate124-foreign-s256-depth2-dm-256-e33.keep
COUNTS=$R/stage146/data/word-counts.npz
BLIND=$R/stage177/data/heads/blind.pt
WEIGHTS=$R/stage165/data/gpt165.pt
DATA=data
LOGS=logs
# the texts named in README, byte for byte
WANT1=4deb2b9b0f44054ac4455c771f3b2bab80141063b192397a90078dd1201da0b4
WANT2=d7d73f6c3005de3ad747f66d6e2fa71edeae8f100df2dfaf1801473137a4a20b
if [ "${MX_SMALL:-0}" = 1 ]; then
  SDATA=data-small; SLOGS=logs-small; SOME="--part dev --first 20"; PART="--part dev"; TRIAL="--trial"
else
  SDATA=data; SLOGS=logs; SOME=""; PART=""; TRIAL=""
fi
for f in "$E8" "$E9" "$MEM/meta.json" "$KEEP" "$COUNTS" "$BLIND" "$WEIGHTS" "$GPT/gpt2/config.json" \
         "$R/stage177/logs/decision.txt" "$R/stage186/logs/check-agree.log"; do
  [ -s "$f" ] || { echo "$f is not there"; exit 1; }
done
grep -q "^  T: blind is taken" $R/stage177/logs/decision.txt || { echo "stage 177 has not taken blind"; exit 1; }
grep -q "FREE186 agree: the same answer at" $R/stage186/logs/check-agree.log \
  || { echo "the check of the collect without pointers (stage 186) has not passed"; exit 1; }
mkdir -p $DATA/states $DATA/cache $SDATA/answers $LOGS $SLOGS || exit 1
say() { echo "$(date -u +%H:%M:%S) $*"; }
free_gb() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }
gone() {  # gone PATH TAIL...: a folder or a file of this stage is removed, when its path ends as one of the tails
  python3 -c 'import os, shutil, sys
path = os.path.abspath(sys.argv[1])
assert "/stage188/" in path and any(path.endswith(tail) for tail in sys.argv[2:]), path
if os.path.isdir(path):
    shutil.rmtree(path)
elif os.path.exists(path):
    os.remove(path)' "$@"
}

# the texts
if ! grep -q "^gold: " $LOGS/text188.log 2>/dev/null || ! [ -s $DATA/other8-1 ] || ! [ -s $DATA/other8-2 ]; then
  python3 -I text188.py --sets "$SETS" --enwik8 "$E8" --out $DATA > $LOGS/text188.log 2>&1 \
    || { echo "text188.py failed: $LOGS/text188.log"; exit 1; }
fi
[ "$(sha256sum $DATA/other8-1 | cut -d" " -f1)" = $WANT1 ] && [ "$(sha256sum $DATA/other8-2 | cut -d" " -f1)" = $WANT2 ] \
  || { echo "the texts are not the texts named in README"; exit 1; }
say "the texts are the texts named in README: $(grep -c "" $DATA/other-probes-1.jsonl) and $(grep -c "" $DATA/other-probes-2.jsonl) questions"

build() {  # build ORDER...: the tables of the library for the two texts
  grep -q "library133 done\|library133 stopped" $LOGS/tables-$1.log 2>/dev/null && return 0
  OMP_NUM_THREADS=1 python3 $R/stage153/tables153.py --also $DATA/other8-1 $DATA/other8-2 -- --enwik8 "$E8" \
    --enwik9 "$E9" --out $DATA/tables --orders "$@" > $LOGS/tables-$1.log 2>&1
}
if ! [ -e $DATA/states/o1/done ] || ! [ -e $DATA/states/o2/done ]; then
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
      [ -s $DATA/tables/size-00900/order-$k.pair.npy ] || { echo "no table of order $k in $DATA/tables"; exit 1; }
    done
    touch $DATA/tables/done
    say "the tables of the library: $(cat $DATA/tables/size-00900/bytes.txt) bytes of enwik9 counted, $(du -sm $DATA/tables | cut -f1) MB"
  fi
  for n in 1 2; do
    [ -e $DATA/states/o$n/done ] && continue
    OMP_NUM_THREADS=4 python3 $R/stage139/prepare139.py --text $DATA/other8-$n --enwik8 "$E8" --source "$MEM" \
      --pairs-from "$KEEP" --cache $DATA/cache-o$n > $LOGS/prepare-o$n.log 2>&1 \
      || { echo "prepare139.py failed: $LOGS/prepare-o$n.log"; exit 1; }
    OMP_NUM_THREADS=4 python3 $R/stage144/states144.py --keep "$KEEP" --out $DATA/states/o$n --text $DATA/other8-$n \
      --cache $DATA/cache-o$n --foreign $DATA/tables/size-00900 --split test > $LOGS/states-o$n.log 2>&1
    [ -e $DATA/states/o$n/done ] || { echo "states144.py failed: $LOGS/states-o$n.log"; exit 1; }
    gone $DATA/cache-o$n /data/cache-o$n || exit 1
    say "the states of the cell are kept: $(grep STATES144 $LOGS/states-o$n.log | cut -c1-130)"
  done
  gone $DATA/tables /data/tables || exit 1
fi

# what the reader takes of a text, with no pointer
for n in 1 2; do
  grep -q "FREE186 collect " $LOGS/collect-o$n.log 2>/dev/null && [ -s $DATA/cache/o$n.npz ] && continue
  OMP_NUM_THREADS=2 python3 $R/stage186/free186.py collect --prefix --relative --counts $COUNTS \
    --states $DATA/states/o$n --probes $DATA/other-probes-$n.jsonl --out $DATA/cache/o$n.npz \
    > $LOGS/collect-o$n.log 2>&1
  grep -q "FREE186 collect " $LOGS/collect-o$n.log && [ -s $DATA/cache/o$n.npz ] \
    || { echo "free186.py collect failed: $LOGS/collect-o$n.log"; exit 1; }
  say "$(grep "FREE186 collect " $LOGS/collect-o$n.log | cut -c1-220)"
done

# the device gives its answers
for n in 1 2; do
  grep -q "SPAN177 blind.pt reads " $SLOGS/read-o$n.log 2>/dev/null && [ -s $SDATA/answers/blind.o$n.jsonl ] && continue
  OMP_NUM_THREADS=4 python3 $R/stage177/span177.py read --span $BLIND --counts $COUNTS --states $DATA/states/o$n \
    --cache $DATA/cache/o$n.npz --device cpu --out $SDATA/answers/blind.o$n.jsonl $PART > $SLOGS/read-o$n.log 2>&1
  grep -q "SPAN177 blind.pt reads " $SLOGS/read-o$n.log && [ -s $SDATA/answers/blind.o$n.jsonl ] \
    || { echo "the reading failed: $SLOGS/read-o$n.log"; exit 1; }
  say "$(grep "SPAN177 blind.pt reads " $SLOGS/read-o$n.log | cut -c1-230)"
done

# the reference writes its answers by itself
grep -q "GEN176 done" $SLOGS/gen.log 2>/dev/null && [ -s $SDATA/gpt176.o1.jsonl ] && [ -s $SDATA/gpt176.o2.jsonl ] || \
  OMP_NUM_THREADS=4 "$GPTPY" -I $R/stage176/gen176.py --model "$GPT/gpt2" --weights $WEIGHTS --out $SDATA $SOME \
    --read o1 $DATA/other8-1 $DATA/other-probes-1.jsonl --read o2 $DATA/other8-2 $DATA/other-probes-2.jsonl \
    > $SLOGS/gen.log 2>&1
grep -q "GEN176 done" $SLOGS/gen.log && [ -s $SDATA/gpt176.o1.jsonl ] && [ -s $SDATA/gpt176.o2.jsonl ] \
  || { echo "gen176.py failed: $SLOGS/gen.log"; exit 1; }
say "$(grep "answers written" $SLOGS/gen.log | cut -c1-200 | tr '\n' ' ')"

python3 decide188.py --answers $SDATA/answers --reference $SDATA --probes $DATA/other-probes-1.jsonl \
  $DATA/other-probes-2.jsonl --gold $DATA/gold.json $TRIAL > $SLOGS/decision.txt 2> $SLOGS/decision.err \
  || { echo "decide188.py failed: $SLOGS/decision.err"; exit 1; }
cat $SLOGS/decision.txt
if [ "${MX_SMALL:-0}" = 1 ]; then
  say "run188 small done: nothing has read the test part"
else
  say "run188 done"
fi
