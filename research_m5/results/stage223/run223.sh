#!/bin/bash
# Stage 223: ten kinds of questions, and the route sees the page.  Nothing is taught and no answer is read: the
# questions of stage 217 (its questions.npz: ten kinds), their pages from the files of SQuAD and MRQA, the weight of
# the page that stage 222 chose.  ten223.py says what is counted.
#
#   MX_SQUAD     the folder with train-v1.1.json and dev-v1.1.json
#   MX_SETS      the folder with the development sets of MRQA; the training sets in train/ of it
#   MX_UPTO=dev  stop before the questions of the test parts are routed (a trial)
#   MX_RESULTS   the folder with the stages (..)
SQUAD=${MX_SQUAD:?the folder with the files of SQuAD}
SETS=${MX_SETS:?the folder with the development sets of MRQA}
cd "$(dirname "$0")" || exit 1
R=${MX_RESULTS:-..}
DATA=data; LOGS=logs
mkdir -p $DATA $LOGS
Q=$R/stage217/data/questions.npz
for f in $Q $R/stage217/law.json $R/stage222/law.json $R/stage222/law-plain.json $R/stage222/page222.py \
         "$SETS/train/HotpotQA.jsonl.gz" "$SETS/TextbookQA.jsonl.gz"; do
  [ -s "$f" ] || { echo "no $f"; exit 1; }
done
export MX_RESULTS=$R OMP_NUM_THREADS=1

step() {  # step NAME command...: the output to logs/NAME.txt
  local name=$1; shift
  "$@" > $LOGS/$name.txt 2> $LOGS/$name.err \
    || { echo "$name failed: $LOGS/$name.err"; tail -n 5 $LOGS/$name.err; exit 1; }
  [ -s $LOGS/$name.err ] || python3 -c 'import os, sys; os.remove(sys.argv[1])' $LOGS/$name.err
}

date -u +"run223 start %H:%M:%S"
[ -s $DATA/pages.npz ] || step describe python3 -I -B ten223.py describe --questions $Q --squad "$SQUAD" \
  --mrqa "$SETS" --out $DATA/pages.npz
[ -s $DATA/pages-plain.npz ] || step describe-plain python3 -I -B ten223.py describe --questions $Q \
  --squad "$SQUAD" --mrqa "$SETS" --out $DATA/pages-plain.npz --plain

decide() {  # decide PART NAME
  step $2 python3 -I -B ten223.py decide --questions $Q --pages $DATA/pages.npz --pages-plain $DATA/pages-plain.npz \
    --law $R/stage222/law.json --law-plain $R/stage222/law-plain.json --part $1
}

decide dev dev
if [ "${MX_UPTO:-test}" = dev ]; then
  date -u +"run223 stops before the test parts %H:%M:%S"
  exit 0
fi
decide test decision
date -u +"run223 done %H:%M:%S"
