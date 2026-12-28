#!/bin/bash
# Stage 197: the place of a page in the search against the word of the reader.  Stage 196 has read every page found
# by itself; fuse197.py teaches laws of a few numbers on the dev half (each on four fifths of it, asked on the fifth
# left), keeps the one that answers most often and reads the test half once with it: the rule F of README.  The cell
# and the reader read nothing: seconds.  Without a decision of stage 196 and its pages read by themselves it does
# not run.
cd "$(dirname "$0")" || exit 1
R=..
D=$R/stage196/data
GOLD=$R/stage175/data/gold.json
mkdir -p logs || exit 1
grep -q "^  G: " $R/stage196/logs/decision.txt 2>/dev/null \
  || { echo "stage 196 has not ended with a decision"; exit 1; }
for f in $D/answers/each.words.jsonl $D/answers/each.seek.jsonl $D/answers/pair.words.jsonl \
         $D/answers/pair.seek.jsonl $D/found.words.jsonl $D/found.seek.jsonl $GOLD; do
  [ -s "$f" ] || { echo "$f is not there"; exit 1; }
done
ARGS="--each $D/answers/each.words.jsonl $D/answers/each.seek.jsonl --found $D/found.words.jsonl
  $D/found.seek.jsonl --joint $D/answers/pair.words.jsonl $D/answers/pair.seek.jsonl --gold $GOLD"
OMP_NUM_THREADS=1 python3 fuse197.py fit $ARGS --out logs/law.json > logs/fit.txt 2> logs/fit.err \
  || { echo "fuse197.py fit failed: logs/fit.err"; exit 1; }
cat logs/fit.txt
OMP_NUM_THREADS=1 python3 fuse197.py test $ARGS --law logs/law.json > logs/decision.txt 2> logs/decision.err \
  || { echo "fuse197.py test failed: logs/decision.err"; exit 1; }
cat logs/decision.txt
echo "$(date -u +%H:%M:%S) run197 done"
