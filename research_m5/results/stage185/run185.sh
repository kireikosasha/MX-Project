#!/bin/bash
# Stage 185: the library grows.  find185.py adds the paragraphs of enwik9 to the 20 thousand paragraphs of SQuAD and
# finds a page for every question again (BM25 of stage 156, no weights): mid8 holds every question alone under the
# page found first when every tenth paragraph of enwik9 has joined the library, wide8 -- when all of them have.  The
# frozen cell reads the two texts with the library of 900 MB (as it read sole8), the device without the pointers
# (blind of stage 177) gives its answers, the reference (GPT-2 small of stage 165, as in stage 176) writes its own
# on the test half of wide8, and decide185.py reads the rules of README next to what both gave on sole8.
# The steps can be repeated.
#
#   MX_ENWIK8, MX_ENWIK9   the texts
#   MX_MEMORY              the memory of enwik8 (stage 114)
#   MX_SQUAD               the folder with train-v1.1.json and dev-v1.1.json
#   MX_GPTPY, MX_GPT       a python with transformers and the folder that holds gpt2
#   MX_SMALL=1             a trial: the search, the tables, the states and what the readings give are made as in
#                          the run and stay for it; the device answers only the dev half, the reference writes its
#                          first nine answers of the dev half, in data-small and logs-small; no rule is read
E8=${MX_ENWIK8:?the path of enwik8}
E9=${MX_ENWIK9:?the path of enwik9}
MEM=${MX_MEMORY:?the memory of enwik8}
SQUAD=${MX_SQUAD:?the folder of SQuAD}
GPTPY=${MX_GPTPY:?a python with transformers}
GPT=${MX_GPT:?the folder that holds gpt2}
DISK=${MX_DISK:-6800}
cd "$(dirname "$0")" || exit 1
R=..
M5=../..
KEEP=$M5/colab/cells/enwik8__rotate124-foreign-s256-depth2-dm-256-e33.keep
FIRST=$M5/colab/pointers/first5.pt
AGAIN=$M5/colab/pointers/shuf5.pt
TAKEN=$M5/colab/pointers/taken.jsonl
COUNTS=$R/stage146/data/word-counts.npz
PROBES=$R/stage145/data/school-probes.jsonl
SOLE=$R/stage168/data/sole
BLIND=$R/stage177/data/heads/blind.pt
WEIGHTS=$R/stage165/data/gpt165.pt
GOLD=$R/stage175/data/gold.json
DATA=data
LOGS=logs
if [ "${MX_SMALL:-0}" = 1 ]; then
  SDATA=data-small; SLOGS=logs-small; PART="--part dev"; SOME="--part dev --first 9"; TRIAL="--trial"
else
  SDATA=data; SLOGS=logs; PART=""; SOME="--part test"; TRIAL=""
fi
for f in "$E8" "$E9" "$MEM/meta.json" "$SQUAD/train-v1.1.json" "$SQUAD/dev-v1.1.json" "$KEEP" "$FIRST" "$AGAIN" \
         "$TAKEN" "$COUNTS" "$PROBES" "$SOLE/sole8" "$SOLE/sole-probes.jsonl" "$BLIND" "$WEIGHTS" \
         "$GPT/gpt2/config.json" "$GOLD" "$R/stage177/data/answers/blind.sole.jsonl" \
         "$R/stage176/data/gpt176.sole.jsonl" "$R/stage177/logs/decision.txt"; do
  [ -s "$f" ] || { echo "$f is not there"; exit 1; }
done
grep -q "^  T: blind is taken" $R/stage177/logs/decision.txt || { echo "stage 177 has not taken blind"; exit 1; }
mkdir -p $DATA/states $DATA/cache $LOGS $SDATA/answers $SLOGS || exit 1
say() { echo "$(date -u +%H:%M:%S) $*"; }
free_gb() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }
disk_mb() { df --output=avail -BM . | tail -1 | tr -dc 0-9; }
gone() {  # gone PATH TAIL...: a folder or a file of this stage is removed, when its path ends as one of the tails
  python3 -c 'import os, shutil, sys
path = os.path.abspath(sys.argv[1])
assert "/stage185/" in path and any(path.endswith(tail) for tail in sys.argv[2:]), path
if os.path.isdir(path):
    shutil.rmtree(path)
elif os.path.exists(path):
    os.remove(path)' "$@"
}

# the search: a page for every question in the larger libraries
if ! { grep -q "FIND185 done" $LOGS/find.log 2>/dev/null && [ -s $DATA/mid8 ] && [ -s $DATA/wide8 ] && [ -s $DATA/find.json ]; }; then
  OMP_NUM_THREADS=4 python3 -I find185.py --train "$SQUAD/train-v1.1.json" --dev "$SQUAD/dev-v1.1.json" --taken $TAKEN \
    --probes $PROBES --sole $SOLE/sole8 --sole-probes $SOLE/sole-probes.jsonl --enwik9 "$E9" --out $DATA \
    > $LOGS/find.log 2>&1
  grep -q "FIND185 done" $LOGS/find.log && [ -s $DATA/mid8 ] && [ -s $DATA/wide8 ] && [ -s $DATA/find.json ] \
    || { echo "find185.py failed: $LOGS/find.log"; exit 1; }
fi
say "$(grep "^the library: .* of enwik9" $LOGS/find.log | cut -c1-200)"
say "$(grep "^the check" $LOGS/find.log | cut -c1-200)"
say "$(grep "^wide .* the test half" $LOGS/find.log | cut -c1-200)"

build() {  # build ORDER...: the tables of the library for the two texts
  grep -q "library133 done\|library133 stopped" $LOGS/tables-$1.log 2>/dev/null && return 0
  OMP_NUM_THREADS=1 python3 $R/stage153/tables153.py --also $DATA/mid8 $DATA/wide8 -- --enwik8 "$E8" \
    --enwik9 "$E9" --out $DATA/tables --orders "$@" > $LOGS/tables-$1.log 2>&1
}
tables() {  # all the orders; three builders side by side when the memory lets
  local g k p1 p2 p3
  [ -e $DATA/tables/done ] && return 0
  if [ "$(free_gb)" -ge 12 ]; then
    build 32 24 16 &
    p1=$!
    build 12 &
    p2=$!
    build 8 &
    p3=$!
    wait $p1 $p2 $p3
  fi
  # what is not built yet (the memory was short, or a builder fell) is built alone
  build 32 24 16
  build 12
  build 8
  for g in 32 12 8; do
    grep -q "library133 done\|library133 stopped" $LOGS/tables-$g.log || { echo "the tables failed: $LOGS/tables-$g.log"; return 1; }
  done
  for k in 8 12 16 24 32; do
    [ -s $DATA/tables/size-00900/order-$k.pair.npy ] || { echo "no table of order $k in $DATA/tables"; return 1; }
  done
  touch $DATA/tables/done
  say "the tables of the library: $(cat $DATA/tables/size-00900/bytes.txt) bytes of enwik9 counted, $(du -sm $DATA/tables | cut -f1) MB"
}
states() {  # states NAME: the states of the cell on the text NAME8
  local name=$1
  [ -e $DATA/states/$name/done ] && return 0
  OMP_NUM_THREADS=4 python3 $R/stage139/prepare139.py --text $DATA/${name}8 --enwik8 "$E8" --source "$MEM" \
    --pairs-from "$KEEP" --cache $DATA/cache-$name > $LOGS/prepare-$name.log 2>&1 \
    || { echo "prepare139.py failed: $LOGS/prepare-$name.log"; return 1; }
  OMP_NUM_THREADS=4 python3 $R/stage144/states144.py --keep "$KEEP" --out $DATA/states/$name --text $DATA/${name}8 \
    --cache $DATA/cache-$name --foreign $DATA/tables/size-00900 --split test > $LOGS/states-$name.log 2>&1
  [ -e $DATA/states/$name/done ] || { echo "states144.py failed: $LOGS/states-$name.log"; return 1; }
  gone $DATA/cache-$name /data/cache-mid /data/cache-wide || return 1
  say "$name: the states of the cell are kept: $(grep STATES144 $LOGS/states-$name.log | cut -c1-120)"
}
if ! { [ -e $DATA/states/mid/done ] && [ -e $DATA/states/wide/done ]; }; then
  [ "$(disk_mb)" -ge "$DISK" ] || { echo "only $(disk_mb) MB of disk"; exit 1; }
  tables || exit 1
  states wide || exit 1
  states mid || exit 1
fi
gone $DATA/tables /stage185/data/tables || exit 1

for name in mid wide; do
  # what the two readings give at the answers (blind takes only the numbers of the search of the candidates)
  grep -q "SPAN175 collect " $LOGS/collect-$name.log 2>/dev/null && [ -s $DATA/cache/$name.npz ] || \
    OMP_NUM_THREADS=1 python3 $R/stage175/span175.py collect --first $FIRST --again $AGAIN --counts $COUNTS \
      --states $DATA/states/$name --probes $DATA/$name-probes.jsonl --out $DATA/cache/$name.npz \
      > $LOGS/collect-$name.log 2>&1
  grep -q "SPAN175 collect " $LOGS/collect-$name.log && [ -s $DATA/cache/$name.npz ] \
    || { echo "span175.py collect failed: $LOGS/collect-$name.log"; exit 1; }
  say "$(grep "SPAN175 collect " $LOGS/collect-$name.log | cut -c1-200)"
  # the device without the pointers gives its answers
  grep -q "SPAN177 blind.pt reads " $SLOGS/read-$name.log 2>/dev/null && [ -s $SDATA/answers/blind.$name.jsonl ] || \
    OMP_NUM_THREADS=4 python3 $R/stage177/span177.py read --span $BLIND --counts $COUNTS --states $DATA/states/$name \
      --cache $DATA/cache/$name.npz --device cpu --out $SDATA/answers/blind.$name.jsonl $PART \
      > $SLOGS/read-$name.log 2>&1
  grep -q "SPAN177 blind.pt reads " $SLOGS/read-$name.log && [ -s $SDATA/answers/blind.$name.jsonl ] \
    || { echo "the reading failed: $SLOGS/read-$name.log"; exit 1; }
  say "$(grep "SPAN177 blind.pt reads " $SLOGS/read-$name.log | cut -c1-230)"
done

# the reference writes its answers by itself on the pages of the largest library
grep -q "GEN176 done" $SLOGS/gen.log 2>/dev/null && [ -s $SDATA/gpt176.wide.jsonl ] || \
  OMP_NUM_THREADS=4 "$GPTPY" -I $R/stage176/gen176.py --model "$GPT/gpt2" --weights $WEIGHTS --out $SDATA $SOME \
    --read wide $DATA/wide8 $DATA/wide-probes.jsonl > $SLOGS/gen.log 2>&1
grep -q "GEN176 done" $SLOGS/gen.log && [ -s $SDATA/gpt176.wide.jsonl ] || { echo "gen176.py failed: $SLOGS/gen.log"; exit 1; }
say "$(grep "answers written" $SLOGS/gen.log | cut -c1-200)"

python3 decide185.py --find $DATA/find.json --probes $DATA --answers $SDATA/answers --reference $SDATA \
  --base $R/stage177/data/answers/blind.sole.jsonl --base-reference $R/stage176/data/gpt176.sole.jsonl --gold $GOLD \
  $TRIAL > $SLOGS/decision.txt 2> $SLOGS/decision.err || { echo "decide185.py failed: $SLOGS/decision.err"; exit 1; }
cat $SLOGS/decision.txt
if [ "${MX_SMALL:-0}" = 1 ]; then say "run185 small done: the device has not read the test half"; else say "run185 done"; fi
