#!/bin/bash
# Stage 207: a rung of the ladder of stage 206 on the processor.  The program of the notebook colab/ladder_206.ipynb
# (stage206/ladder206.sh) is run as it is, whole, for one net: BERT-mini as it was pre-trained (frozen, nobody
# taught it to answer) takes the place of the cell, the reader of the device is taught over its states as blind was
# (five school texts, five epochs, the epoch chosen by the dev half of the questions alone), and the pair answers
# the questions of SQuAD alone under their pages and the questions of the five other sets of stage 188.
# decide207.py reads the rules of README next to the device (stages 177, 188), to the same net taught whole (stages
# 184, 200) and, when its answers are there, to BERT-tiny frozen under the same reader (stage 205).
#
#   MX_ENWIK8    the file (the texts are laid into it)
#   MX_SQUAD     the folder with train-v1.1.json and dev-v1.1.json
#   MX_MRQA      the folder with NAME.jsonl.gz of the five sets
#   MX_NETS_DIR  the folder with mini/: config.json, vocab.txt and the pre-trained weights
#   MX_PY        a python with transformers
#   MX_CORES     the cores of the machine (default 4)
E8=${MX_ENWIK8:?the path of enwik8}
SQUAD=${MX_SQUAD:?the folder with the files of SQuAD}
SETS=${MX_MRQA:?the folder with the files of the five other sets}
NETS_DIR=${MX_NETS_DIR:?the folder with the folder of the net}
PY=${MX_PY:?a python with transformers}
CORES=${MX_CORES:-4}
cd "$(dirname "$0")" || exit 1
HERE=$(pwd)
R=..
NET=mini
W=$HERE/data
WIDE=$R/stage199/data/answers                     # blind.alone.jsonl, blind.o1.jsonl, blind.o2.jsonl: the device
WHOLE_HOME=$R/stage184/data/bert184.$NET.alone.jsonl  # the same net taught whole, at home
WHOLE_OTHER=$R/stage200/data/bert184.$NET            # .o1.jsonl, .o2.jsonl: on the five other sets
for f in "$E8" "$SQUAD/train-v1.1.json" "$SQUAD/dev-v1.1.json" "$NETS_DIR/$NET/config.json" \
         "$NETS_DIR/$NET/vocab.txt" "$HERE/../../colab/pointers/taken.jsonl" $R/stage206/ladder206.sh \
         $R/stage206/enc206.py "$WIDE/blind.alone.jsonl" "$WIDE/blind.o1.jsonl" "$WIDE/blind.o2.jsonl" \
         "$WHOLE_HOME" "$WHOLE_OTHER.o1.jsonl" "$WHOLE_OTHER.o2.jsonl"; do
  [ -s "$f" ] || { echo "$f is not there"; exit 1; }
done
mkdir -p "$W" logs || exit 1
say() { echo "$(date -u +%H:%M:%S) $*"; }
say "run207: the rung of $NET of ladder206.sh on the processor, $CORES cores"
MX_ENWIK8=$E8 MX_SQUAD=$SQUAD MX_MRQA=$SETS MX_NETS_DIR=$NETS_DIR MX_WORK=$W \
  MX_TAKEN=$HERE/../../colab/pointers/taken.jsonl MX_NETS=$NET MX_DEVICE=cpu MX_PY=$PY MX_CORES=$CORES MX_QUICK=0 \
  bash $R/stage206/ladder206.sh
code=$?
cp "$W"/logs/*.log logs/ 2>/dev/null
[ $code = 0 ] || { echo "ladder206.sh failed ($code)"; exit 1; }
python3 decide207.py --work "$W" --net $NET --wide "$WIDE" --whole-home "$WHOLE_HOME" \
  --whole-other "$WHOLE_OTHER.{}.jsonl" --small $R/stage205/data/answers > logs/decision.txt 2> logs/decision.err \
  || { cat logs/decision.txt; tail -n 5 logs/decision.err; echo "decide207.py failed: logs/decision.err"; exit 1; }
cat logs/decision.txt
say "run207 done"
