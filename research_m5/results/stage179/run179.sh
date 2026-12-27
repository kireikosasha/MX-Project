#!/bin/bash
# Stage 179: the device without the pointers.  Stage 177 teaches the third reader with nothing of the first and the
# second reading (blind); if its rule P does not say that the third reading stands on the two readings, that reader
# reads here both halves of the questions that stand alone -- under their own pages (alone) and under the pages a
# search found (sole) -- from the states of the cell and the numbers of the search stage 175 kept (data/states,
# data/cache: the same files, kept from the cleaning), and decide179.py puts its answers next to the device of
# stage 175 and to the reference of stage 176 and reads the rules of README on the test half.
# Nothing is taught.  About two minutes.
cd "$(dirname "$0")" || exit 1
R=..
COUNTS=$R/stage146/data/word-counts.npz
HEAD=$R/stage177/data/heads/blind.pt
SEEN=$R/stage177/logs/decision.txt
DATA=data
LOGS=logs
say() { echo "$(date -u +%H:%M:%S) $*"; }
mkdir -p $DATA/answers $LOGS || exit 1
grep -q "^  P: " $SEEN 2>/dev/null || { echo "stage 177 has no decision: $SEEN"; exit 1; }
if grep -q "^  P: the third reading stands on the two readings" $SEEN; then
  { echo "Stage 179: not run -- stage 177 says that the third reading stands on the two readings:"
    grep "^  P: " $SEEN; } > $LOGS/decision.txt
  cat $LOGS/decision.txt
  say "run179 done: the test half is not read"
  exit 0
fi
for f in $COUNTS $HEAD $DATA/cache/alone.npz $DATA/cache/sole.npz $R/stage175/data/gold.json \
         $R/stage175/data/answers/look.alone.jsonl $R/stage175/data/answers/look.sole.jsonl \
         $R/stage176/data/gpt176.alone.jsonl $R/stage176/data/gpt176.sole.jsonl; do
  [ -s $f ] || { echo "$f is not there"; exit 1; }
done
grep -q "the reader taken is look" $R/stage175/logs/decision.txt || { echo "the base of stage 177 is not look"; exit 1; }
for text in alone sole; do
  [ -e $DATA/states/$text/done ] || { echo "the states of $text are not kept: $DATA/states/$text"; exit 1; }
  OMP_NUM_THREADS=4 python3 $R/stage177/span177.py read --span $HEAD --counts $COUNTS --states $DATA/states/$text \
    --cache $DATA/cache/$text.npz --device cpu --out $DATA/answers/blind.$text.jsonl > $LOGS/read-blind-$text.log 2>&1
  grep -q "SPAN177 blind.pt reads " $LOGS/read-blind-$text.log && [ -s $DATA/answers/blind.$text.jsonl ] \
    || { echo "the reading failed: $LOGS/read-blind-$text.log"; exit 1; }
  say "$(grep "SPAN177 blind.pt reads " $LOGS/read-blind-$text.log | cut -c1-230)"
done
python3 decide179.py --blind $DATA/answers --base $R/stage175/data/answers --base-name look \
  --reference $R/stage176/data --gold $R/stage175/data/gold.json > $LOGS/decision.txt 2> $LOGS/decision.err \
  || { echo "decide179.py failed: $LOGS/decision.err"; exit 1; }
cat $LOGS/decision.txt
say "run179 done"
