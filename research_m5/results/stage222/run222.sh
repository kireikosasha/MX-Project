#!/bin/bash
# Stage 222: the route sees the page.  Nothing is taught and no text is read by a reader: the questions of stage 218
# (its questions.npz), the answers the files of stages 218 and 219 gave to them, and the pages of the questions, taken
# from the files of SQuAD and MRQA as the texts of the device hold them.  page222.py says what is counted.
#
#   MX_SQUAD     the folder with train-v1.1.json and dev-v1.1.json
#   MX_TRAIN     the folder with the training sets of MRQA (NAME.jsonl.gz)
#   MX_SETS      the folder with the development sets of MRQA
#   MX_UPTO=dev  stop before the test parts are read (a trial)
#   MX_RESULTS   the folder with the stages (..)
SQUAD=${MX_SQUAD:?the folder with the files of SQuAD}
TRAIN=${MX_TRAIN:?the folder with the training sets of MRQA}
SETS=${MX_SETS:?the folder with the development sets of MRQA}
cd "$(dirname "$0")" || exit 1
R=${MX_RESULTS:-..}
DATA=data; LOGS=logs
mkdir -p $DATA $LOGS
Q=$R/stage218/data/questions.npz
NEWS=$R/stage218/data/gold-3.json
for f in $Q $NEWS $R/stage218/data/answers/words.alone.jsonl $R/stage218/data/answers/re.o3.jsonl \
         $R/stage219/data/answers/nq.alone.jsonl $R/stage219/data/answers/re.o3.jsonl $R/stage217/law.json; do
  [ -s $f ] || { echo "no $f"; exit 1; }
done
export MX_RESULTS=$R OMP_NUM_THREADS=1

step() {  # step NAME command...: the output to logs/NAME.txt
  local name=$1; shift
  "$@" > $LOGS/$name.txt 2> $LOGS/$name.err \
    || { echo "$name failed: $LOGS/$name.err"; tail -n 5 $LOGS/$name.err; exit 1; }
  [ -s $LOGS/$name.err ] || python3 -c 'import os, sys; os.remove(sys.argv[1])' $LOGS/$name.err
}

date -u +"run222 start %H:%M:%S"
[ -s $DATA/pages.npz ] || step describe python3 -I -B page222.py describe --questions $Q --squad "$SQUAD" \
  --train "$TRAIN" --mrqa "$SETS" --out $DATA/pages.npz
[ -s $DATA/pages-plain.npz ] || step describe-plain python3 -I -B page222.py describe --questions $Q \
  --squad "$SQUAD" --train "$TRAIN" --mrqa "$SETS" --out $DATA/pages-plain.npz --plain
step design python3 -I -B page222.py design --questions $Q --pages $DATA/pages.npz --out law.json
step design-plain python3 -I -B page222.py design --questions $Q --pages $DATA/pages-plain.npz --out law-plain.json

decide() {  # decide PART NAME
  step $2 python3 -I -B page222.py decide --questions $Q --pages $DATA/pages.npz --law law.json \
    --pages-plain $DATA/pages-plain.npz --law-plain law-plain.json --part $1 --answers $R/stage218/data/answers \
    --rehearsal $R/stage219/data/answers --gold-news $NEWS
}

decide dev dev
if [ "${MX_UPTO:-test}" = dev ]; then
  date -u +"run222 stops before the test parts %H:%M:%S"
  exit 0
fi
decide test decision
date -u +"run222 done %H:%M:%S"
