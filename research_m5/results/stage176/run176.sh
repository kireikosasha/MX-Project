#!/bin/bash
# Stage 176: the reference by the measure of stage 175.  GPT-2 small of stage 165 (the kept weights) writes its
# answers by itself -- the likeliest token at every step until a line ends (gen176.py) -- to the questions of the
# test half that stand alone under their pages (alone8) and under the pages a search found (sole8); decide176.py
# scores them by the rules of SQuAD next to the answers the device gave in stage 175.
#
#   MX_GPTPY, MX_GPT   a python with transformers and the folder that holds gpt2
#   MX_SQUAD           the folder with dev-v1.1.json (only if stage 175 has not kept the answers people gave)
#   MX_FIRST=N         a trial: only the first N answers of the dev half of every text, in data-small and
#                      logs-small; the test half is not read
GPTPY=${MX_GPTPY:?a python with transformers}
GPT=${MX_GPT:?the folder that holds gpt2}
cd "$(dirname "$0")" || exit 1
R=..
WEIGHTS=$R/stage165/data/gpt165.pt
ALONE=$R/stage162/data
SOLE=$R/stage168/data/sole
if [ -n "${MX_FIRST:-}" ]; then
  DATA=data-small; LOGS=logs-small; PART="--part dev --first $MX_FIRST"
else
  DATA=data; LOGS=logs; PART="--part test"
fi
for f in "$WEIGHTS" "$GPT/gpt2/config.json" "$ALONE/alone8" "$ALONE/alone-probes.jsonl" "$SOLE/sole8" \
         "$SOLE/sole-probes.jsonl"; do
  [ -s "$f" ] || { echo "$f is not there"; exit 1; }
done
mkdir -p $DATA $LOGS || exit 1
GOLD=$R/stage175/data/gold.json
if ! [ -s $GOLD ]; then
  GOLD=$DATA/gold.json
  [ -s $GOLD ] || python3 -I $R/stage175/gold175.py --dev "${MX_SQUAD:?the folder with dev-v1.1.json}/dev-v1.1.json" \
    --out $GOLD > $LOGS/gold.log 2>&1 || { echo "gold175.py failed: $LOGS/gold.log"; exit 1; }
fi
grep -q "GEN176 done" $LOGS/gen.log 2>/dev/null && [ -s $DATA/gpt176.alone.jsonl ] && [ -s $DATA/gpt176.sole.jsonl ] || \
  OMP_NUM_THREADS=4 "$GPTPY" -I gen176.py --model "$GPT/gpt2" --weights $WEIGHTS --out $DATA $PART \
    --read alone $ALONE/alone8 $ALONE/alone-probes.jsonl --read sole $SOLE/sole8 $SOLE/sole-probes.jsonl \
    > $LOGS/gen.log 2>&1
grep -q "GEN176 done" $LOGS/gen.log && [ -s $DATA/gpt176.alone.jsonl ] && [ -s $DATA/gpt176.sole.jsonl ] \
  || { echo "gen176.py failed: $LOGS/gen.log"; exit 1; }
[ -n "${MX_FIRST:-}" ] && { grep "answers written" $LOGS/gen.log | cut -c1-200; echo "run176 small done"; exit 0; }
python3 decide176.py --data $DATA --gold $GOLD --device $R/stage175/data/answers > $LOGS/decision.txt 2> $LOGS/decision.err \
  || { echo "decide176.py failed: $LOGS/decision.err"; exit 1; }
cat $LOGS/decision.txt
echo "$(date -u +%H:%M:%S) run176 done"
