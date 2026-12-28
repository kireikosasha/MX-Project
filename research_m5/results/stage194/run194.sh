#!/bin/bash
# Stage 194: the reader of three pages with the new search.  Stage 182 read the library once and taught a reader
# over a question and the pages a search found; here the pages of every question of the two halves are found again
# by the law of stage 193 (found194.py), and the same reader, not taught again, answers from the first 1, 3, 5, 10
# of them (pair182.py read).  No page and no question is read by the cell again: the states of stage 182 (the
# library) and of stage 181 (the questions read apart) are used as they are.  decide194.py reads the rule of README
# next to what the reader gave with the pages of the search over the words alone (stage 182).
#
#   MX_SQUAD     the folder with train-v1.1.json and dev-v1.1.json
#   MX_SMALL=1   a trial: the search says the dev half only and the reader answers only the dev half, in data-small
#                and logs-small; no rule is read
SQUAD=${MX_SQUAD:?the folder of SQuAD}
cd "$(dirname "$0")" || exit 1
R=..
M5=../..
TAKEN=$M5/colab/pointers/taken.jsonl
COUNTS=$R/stage146/data/word-counts.npz
GOLD=$R/stage175/data/gold.json
APART=$R/stage181/data/states/apart
PROBES=$R/stage181/data/apart-probes.jsonl
BASE=$R/stage182/data
PAIR=$BASE/heads/pair.pt
DATA=data
if [ "${MX_SMALL:-0}" = 1 ]; then
  SDATA=data-small; SLOGS=logs-small; PART="--part dev"; SAY="dev"; TRIAL="--trial"
else
  SDATA=data; SLOGS=logs; PART=""; SAY="dev test"; TRIAL=""
fi
for f in "$SQUAD/train-v1.1.json" "$SQUAD/dev-v1.1.json" "$TAKEN" "$COUNTS" "$GOLD" "$PROBES" "$PAIR" \
         "$BASE/lib-pages.jsonl" "$BASE/found.jsonl" "$BASE/answers/pair.jsonl" "$R/stage182/logs/decision.txt" \
         "$R/stage177/data/answers/blind.sole.jsonl" "$R/stage176/data/gpt176.sole.jsonl"; do
  [ -s "$f" ] || { echo "$f is not there"; exit 1; }
done
grep -q "^  H: " $R/stage182/logs/decision.txt || { echo "stage 182 has not ended with a decision"; exit 1; }
[ -e $APART/done ] || { echo "the states of the questions read apart are not there: $APART"; exit 1; }
TEXTS=$(python3 -c 'import json, sys
print(max(json.loads(l)["text"] for l in open(sys.argv[1])))' $BASE/lib-pages.jsonl) || exit 1
LIBS=""
for k in $(seq 1 "$TEXTS"); do
  LIBS="$LIBS $BASE/states/lib-$k"
  [ -e $BASE/states/lib-$k/done ] || { echo "the states of the library are not there: $BASE/states/lib-$k"; exit 1; }
done
mkdir -p $DATA $SDATA/answers $SLOGS || exit 1
say() { echo "$(date -u +%H:%M:%S) $*"; }

# the pages of every question by the new law (a run after a trial writes the same lines again)
if ! { grep -q "FOUND194 done" $SLOGS/found.log 2>/dev/null && [ -s $DATA/found-seek.jsonl ] && [ -s $SDATA/found.json ]; }; then
  OMP_NUM_THREADS=1 python3 -I found194.py --train "$SQUAD/train-v1.1.json" --dev "$SQUAD/dev-v1.1.json" \
    --taken $TAKEN --pages $BASE/lib-pages.jsonl --found $BASE/found.jsonl --out $DATA/found-seek.jsonl \
    --numbers $SDATA/found.json --say $SAY > $SLOGS/found.log 2>&1
  grep -q "FOUND194 done" $SLOGS/found.log && [ -s $DATA/found-seek.jsonl ] && [ -s $SDATA/found.json ] \
    || { echo "found194.py failed: $SLOGS/found.log"; exit 1; }
fi
say "$(grep "^the check" $SLOGS/found.log | cut -c1-200)"
say "$(grep "^seek, the dev half" $SLOGS/found.log | cut -c1-200)"

# the reader of stage 182, as it is, answers from the pages of the new search
if ! { grep -q "PAIR182 .* reads " $SLOGS/read-pair.log 2>/dev/null && [ -s $SDATA/answers/pair.jsonl ]; }; then
  OMP_NUM_THREADS=4 python3 $R/stage182/pair182.py read --pair $PAIR --lib $LIBS --pages $BASE/lib-pages.jsonl \
    --found $DATA/found-seek.jsonl --apart $APART --apart-probes $PROBES --counts $COUNTS --device cpu \
    --many 1 3 5 10 --out $SDATA/answers/pair.jsonl $PART > $SLOGS/read-pair.log 2>&1
fi
grep -q "PAIR182 .* reads " $SLOGS/read-pair.log && [ -s $SDATA/answers/pair.jsonl ] \
  || { echo "the reading failed: $SLOGS/read-pair.log"; exit 1; }
say "$(grep "PAIR182 .* reads " $SLOGS/read-pair.log | cut -c1-260)"

python3 decide194.py --numbers $SDATA/found.json --answers $SDATA/answers/pair.jsonl --base $BASE/answers/pair.jsonl \
  --blind $R/stage177/data/answers/blind.sole.jsonl --reference $R/stage176/data/gpt176.sole.jsonl --gold $GOLD \
  $TRIAL > $SLOGS/decision.txt 2> $SLOGS/decision.err || { echo "decide194.py failed: $SLOGS/decision.err"; exit 1; }
cat $SLOGS/decision.txt
if [ "${MX_SMALL:-0}" = 1 ]; then say "run194 small done: the reader has not read the test half"; else say "run194 done"; fi
