#!/bin/bash
# Stage 183: the page is edited -- does the device without the pointers follow it, by the direct measure?  The text
# edit8 of stage 159 (every question of the test half alone on its page, three times: the paragraph as it is, with
# the answer of another question in the place of its answer, with a made-up string there) is read by the frozen
# cell once more; the third reader that gets nothing of the two readings (blind of stage 177) and the reader of
# stage 175 (look) give a run of words of the page; the reference (GPT-2 small of stage 165) writes its answer by
# itself as in stage 176.  decide183.py scores the answers by the rules of SQuAD against the string that stands on
# the page and reads the rules of README.  Nothing is taught.  The steps can be repeated.
#
#   MX_ENWIK8, MX_ENWIK9   the paths of enwik8 and enwik9
#   MX_MEMORY              the memory of the 90 MB of enwik8 (cache-standard of stage 114)
#   MX_GPTPY, MX_GPT       a python with transformers and the folder that holds gpt2
#   MX_DISK                the free megabytes the run asks for at its start (default 4500)
#   MX_SMALL=1             a trial: the tables, the states, what the readings give and the answers of the device
#                          are made as in the run and stay for it; the reference writes only its first nine
#                          answers, in data-small and logs-small; no rule is read
E8=${MX_ENWIK8:?the path of enwik8}
E9=${MX_ENWIK9:?the path of enwik9}
MEM=${MX_MEMORY:?the memory of enwik8}
GPTPY=${MX_GPTPY:?a python with transformers}
GPT=${MX_GPT:?the folder that holds gpt2}
DISK=${MX_DISK:-4500}
cd "$(dirname "$0")" || exit 1
R=..
M5=../..
KEEP=$M5/colab/cells/enwik8__rotate124-foreign-s256-depth2-dm-256-e33.keep
FIRST=$M5/colab/pointers/first5.pt
AGAIN=$M5/colab/pointers/shuf5.pt
COUNTS=$R/stage146/data/word-counts.npz
OLD=$R/stage159/data
BLIND=$R/stage177/data/heads/blind.pt
LOOK=$R/stage175/data/heads/look.pt
WEIGHTS=$R/stage165/data/gpt165.pt
GOLD=$R/stage175/data/gold.json
DATA=data
LOGS=logs
if [ "${MX_SMALL:-0}" = 1 ]; then
  SDATA=data-small; SLOGS=logs-small; SOME="--first 9"
else
  SDATA=data; SLOGS=logs; SOME=""
fi
for f in "$E8" "$E9" "$MEM/meta.json" "$KEEP" "$FIRST" "$AGAIN" "$COUNTS" "$OLD/edit8" "$OLD/edit-probes.jsonl" \
         "$R/stage159/logs/text159.log" "$BLIND" "$LOOK" "$WEIGHTS" "$GPT/gpt2/config.json" "$GOLD" \
         "$R/stage177/logs/decision.txt"; do
  [ -s "$f" ] || { echo "$f is not there"; exit 1; }
done
grep -q "^  T: blind is taken" $R/stage177/logs/decision.txt || { echo "stage 177 has not taken blind"; exit 1; }
mkdir -p $DATA/states $DATA/cache $DATA/answers $LOGS $SDATA $SLOGS || exit 1
say() { echo "$(date -u +%H:%M:%S) $*"; }
free_gb() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }
gone() {  # gone PATH TAIL...: a folder or a file of this stage is removed, when its path ends as one of the tails
  python3 -c 'import os, shutil, sys
path = os.path.abspath(sys.argv[1])
assert "/stage183/" in path and any(path.endswith(tail) for tail in sys.argv[2:]), path
if os.path.isdir(path):
    shutil.rmtree(path)
elif os.path.exists(path):
    os.remove(path)' "$@"
}

# the text is the text of stage 159, byte for byte
want=$(grep "^edit8: " $R/stage159/logs/text159.log | grep -o "sha256 [0-9a-f]*" | cut -d" " -f2)
have=$(sha256sum "$OLD/edit8" | cut -d" " -f1)
[ -n "$want" ] && [ "$want" = "$have" ] || { echo "edit8 is not the text of stage 159"; exit 1; }
say "the text is the text of stage 159"

build() {  # build ORDER...: the tables of the library for the text
  grep -q "library133 done\|library133 stopped" $LOGS/tables-$1.log 2>/dev/null && return 0
  OMP_NUM_THREADS=1 python3 $R/stage153/tables153.py --also $OLD/edit8 -- --enwik8 "$E8" --enwik9 "$E9" \
    --out $DATA/tables --orders "$@" > $LOGS/tables-$1.log 2>&1
}
if ! [ -e $DATA/states/edit/done ]; then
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
  OMP_NUM_THREADS=4 python3 $R/stage139/prepare139.py --text $OLD/edit8 --enwik8 "$E8" --source "$MEM" \
    --pairs-from "$KEEP" --cache $DATA/cache-edit > $LOGS/prepare-edit.log 2>&1 \
    || { echo "prepare139.py failed: $LOGS/prepare-edit.log"; exit 1; }
  OMP_NUM_THREADS=4 python3 $R/stage144/states144.py --keep "$KEEP" --out $DATA/states/edit --text $OLD/edit8 \
    --cache $DATA/cache-edit --foreign $DATA/tables/size-00900 --split test > $LOGS/states-edit.log 2>&1
  [ -e $DATA/states/edit/done ] || { echo "states144.py failed: $LOGS/states-edit.log"; exit 1; }
  gone $DATA/cache-edit /data/cache-edit || exit 1
  gone $DATA/tables /data/tables || exit 1
  say "the states of the cell are kept: $(grep STATES144 $LOGS/states-edit.log | cut -c1-120)"
fi

# what the two readings give at the answers (the reader look needs it; blind takes only the numbers of the search)
grep -q "SPAN175 collect " $LOGS/collect-edit.log 2>/dev/null && [ -s $DATA/cache/edit.npz ] || \
  OMP_NUM_THREADS=1 python3 $R/stage175/span175.py collect --first $FIRST --again $AGAIN --counts $COUNTS \
    --states $DATA/states/edit --probes $OLD/edit-probes.jsonl --out $DATA/cache/edit.npz > $LOGS/collect-edit.log 2>&1
grep -q "SPAN175 collect " $LOGS/collect-edit.log && [ -s $DATA/cache/edit.npz ] \
  || { echo "span175.py collect failed: $LOGS/collect-edit.log"; exit 1; }
say "$(grep "SPAN175 collect " $LOGS/collect-edit.log | cut -c1-200)"

# the device gives its answers: without the pointers (blind) and with them (look)
grep -q "SPAN177 blind.pt reads " $LOGS/read-blind.log 2>/dev/null && [ -s $DATA/answers/blind.edit.jsonl ] || \
  OMP_NUM_THREADS=4 python3 $R/stage177/span177.py read --span $BLIND --counts $COUNTS --states $DATA/states/edit \
    --cache $DATA/cache/edit.npz --device cpu --out $DATA/answers/blind.edit.jsonl > $LOGS/read-blind.log 2>&1
grep -q "SPAN177 blind.pt reads " $LOGS/read-blind.log && [ -s $DATA/answers/blind.edit.jsonl ] \
  || { echo "the reading failed: $LOGS/read-blind.log"; exit 1; }
say "$(grep "SPAN177 blind.pt reads " $LOGS/read-blind.log | cut -c1-230)"
grep -q "SPAN175 look.pt reads " $LOGS/read-look.log 2>/dev/null && [ -s $DATA/answers/look.edit.jsonl ] || \
  OMP_NUM_THREADS=4 python3 $R/stage175/span175.py read --span $LOOK --counts $COUNTS --states $DATA/states/edit \
    --cache $DATA/cache/edit.npz --out $DATA/answers/look.edit.jsonl > $LOGS/read-look.log 2>&1
grep -q "SPAN175 look.pt reads " $LOGS/read-look.log && [ -s $DATA/answers/look.edit.jsonl ] \
  || { echo "the reading failed: $LOGS/read-look.log"; exit 1; }
say "$(grep "SPAN175 look.pt reads " $LOGS/read-look.log | cut -c1-230)"

# the reference writes its answers by itself
grep -q "GEN176 done" $SLOGS/gen.log 2>/dev/null && [ -s $SDATA/gpt176.edit.jsonl ] || \
  OMP_NUM_THREADS=4 "$GPTPY" -I $R/stage176/gen176.py --model "$GPT/gpt2" --weights $WEIGHTS --out $SDATA $SOME \
    --read edit $OLD/edit8 $OLD/edit-probes.jsonl > $SLOGS/gen.log 2>&1
grep -q "GEN176 done" $SLOGS/gen.log && [ -s $SDATA/gpt176.edit.jsonl ] || { echo "gen176.py failed: $SLOGS/gen.log"; exit 1; }
say "$(grep "answers written" $SLOGS/gen.log | cut -c1-200)"

if [ "${MX_SMALL:-0}" = 1 ]; then
  python3 decide183.py --answers $DATA/answers --reference $SDATA --probes $OLD/edit-probes.jsonl --gold $GOLD --trial \
    > $SLOGS/decision.txt 2> $SLOGS/decision.err || { echo "decide183.py failed: $SLOGS/decision.err"; exit 1; }
  cat $SLOGS/decision.txt
  say "run183 small done"
  exit 0
fi
python3 decide183.py --answers $DATA/answers --reference $DATA --probes $OLD/edit-probes.jsonl --gold $GOLD \
  > $LOGS/decision.txt 2> $LOGS/decision.err || { echo "decide183.py failed: $LOGS/decision.err"; exit 1; }
cat $LOGS/decision.txt
say "run183 done"
