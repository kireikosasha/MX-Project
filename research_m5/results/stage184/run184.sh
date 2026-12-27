#!/bin/bash
# Stage 184: a reference of the weight class of the device.  Two small pre-trained BERTs (Turc et al., 2019: 2 layers
# of 128 numbers, 4.4 million weights; 4 layers of 256, 11.1 million) are taught on the 76653 questions of the school
# of the device to give the begin and the end of the answer in the page, the dev half of the questions people asked
# keeps the epoch (and the rate of the smaller one), and they read what the device without the pointers has read:
# the test half alone on its own page (alone8), alone on the page a search found first (sole8) and the edited pages
# of stage 159 (edit8).  decide184.py scores the answers by the rules of SQuAD next to the answers of the device
# (stages 177 and 183) and of GPT-2 small that writes by itself (stages 176 and 183) and reads the rules of README.
# The steps can be repeated.
#
#   MX_SQUAD     the folder with train-v1.1.json
#   MX_BERT      the folder with tiny/ and mini/: config.json, vocab.txt and the pre-trained weights of each
#   MX_PY        a python with transformers
#   MX_SMALL=1   a trial: 40 steps an epoch, 200 questions of the dev half, 60 answers a text; data-small and
#                logs-small; no rule is read.  It says how long an epoch of each model takes: when the trial says
#                an epoch of the bigger model takes more than 150 minutes, the run gives it one epoch, else two.
SQUAD=${MX_SQUAD:?the folder of SQuAD}
BERT=${MX_BERT:?the folder with the pre-trained models}
PY=${MX_PY:?a python with transformers}
cd "$(dirname "$0")" || exit 1
R=..
IDS="$R/stage145/data/school-probes.jsonl $R/stage151/data/school-probes-2.jsonl $R/stage151/data/school-probes-3.jsonl"
IDS="$IDS $R/stage151/data/school-probes-4.jsonl $R/stage151/data/school-probes-5.jsonl"
ALONE="$R/stage162/data/alone8 $R/stage162/data/alone-probes.jsonl"
SOLE="$R/stage168/data/sole/sole8 $R/stage168/data/sole/sole-probes.jsonl"
EDIT="$R/stage159/data/edit8 $R/stage159/data/edit-probes.jsonl"
GOLD=$R/stage175/data/gold.json
if [ "${MX_SMALL:-0}" = 1 ]; then
  DATA=data-small; LOGS=logs-small; QUICK="--steps 40 --some 200"; FEW="--some 60"; TRIAL="--trial"
  TINY=1; MINI=1
else
  DATA=data; LOGS=logs; QUICK=""; FEW=""; TRIAL=""
  TINY=3; MINI=2
  took=$(grep -o "a whole epoch of [0-9]* steps takes about [0-9]* minutes" logs-small/teach-mini-1e-4.log 2>/dev/null \
         | head -1 | grep -o "[0-9]* minutes" | tr -dc 0-9)
  [ -n "$took" ] && [ "$took" -gt 150 ] && MINI=1
fi
for f in "$SQUAD/train-v1.1.json" $IDS $ALONE $SOLE $EDIT $GOLD "$BERT/tiny/config.json" "$BERT/tiny/vocab.txt" \
         "$BERT/tiny/model.safetensors" "$BERT/mini/config.json" "$BERT/mini/vocab.txt" "$BERT/mini/pytorch_model.bin" \
         $R/stage177/data/answers/blind.alone.jsonl $R/stage177/data/answers/blind.sole.jsonl \
         $R/stage183/data/answers/blind.edit.jsonl $R/stage176/data/gpt176.alone.jsonl \
         $R/stage176/data/gpt176.sole.jsonl $R/stage183/data/gpt176.edit.jsonl; do
  [ -s "$f" ] || { echo "$f is not there"; exit 1; }
done
# the pre-trained weights are the files README names
have=$(sha256sum "$BERT/tiny/model.safetensors" "$BERT/mini/pytorch_model.bin" "$BERT/tiny/vocab.txt" "$BERT/mini/vocab.txt" | cut -c1-16 | tr "\n" " ")
[ "$have" = "7fb69ad9f6866d89 01671831dfec6818 07eced375cec144d 07eced375cec144d " ] \
  || { echo "the pre-trained weights are not the files of README: $have"; exit 1; }
mkdir -p $DATA $LOGS || exit 1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4
say() { echo "$(date -u +%H:%M:%S) $*"; }

teach() {  # teach NAME MODEL RATE EPOCHS
  grep -q "BERT184 teach done" $LOGS/teach-$1.log 2>/dev/null && [ -s $DATA/$1.pt ] && return 0
  "$PY" -I bert184.py teach --model "$BERT/$2" --train "$SQUAD/train-v1.1.json" --ids $IDS --dev $ALONE --gold $GOLD \
    --rate $3 --epochs $4 $QUICK --out $DATA/$1.pt > $LOGS/teach-$1.log 2>&1
  grep -q "BERT184 teach done" $LOGS/teach-$1.log && [ -s $DATA/$1.pt ] || { echo "the teaching failed: $LOGS/teach-$1.log"; exit 1; }
  say "$(grep "a whole epoch of" $LOGS/teach-$1.log | head -1 | sed 's/^ *//' | cut -c1-120)"
  say "$(grep "BERT184 teach done" $LOGS/teach-$1.log | cut -c1-220)"
}
teach tiny-1e-4 tiny 1e-4 $TINY
teach tiny-3e-4 tiny 3e-4 $TINY
teach mini-1e-4 mini 1e-4 $MINI

# the rate of the smaller model: the one the dev half likes more (the exact match, then F1)
PICK=$(python3 -c '
import re, sys
best = None
for name in ("tiny-1e-4", "tiny-3e-4"):
    line = [l for l in open(sys.argv[1] + "/teach-" + name + ".log") if "BERT184 teach done" in l][-1]
    em, f1 = map(float, re.search(r"the exact match ([0-9.]+) %, F1 ([0-9.]+) %", line).groups())
    if best is None or (em, f1) > best[:2]:
        best = (em, f1, name)
print(best[2])' $LOGS) || { echo "the rate of the smaller model is not chosen"; exit 1; }
[ -s $DATA/$PICK.pt ] || { echo "the kept weights of $PICK are not there"; exit 1; }
say "the dev half takes $PICK for the smaller model"

reads() {  # reads NAME MODEL WEIGHTS
  grep -q "BERT184 read done" $LOGS/read-$1.log 2>/dev/null && grep -q "weights $3\$" $LOGS/read-$1.log \
    && [ -s $DATA/bert184.$1.alone.jsonl ] && [ -s $DATA/bert184.$1.sole.jsonl ] && [ -s $DATA/bert184.$1.edit.jsonl ] && return 0
  "$PY" -I bert184.py read --model "$BERT/$2" --weights $DATA/$3.pt --name $1 --out $DATA --part test $FEW \
    --read alone $ALONE --read sole $SOLE --read edit $EDIT > $LOGS/read-$1.log 2>&1
  grep -q "BERT184 read done" $LOGS/read-$1.log || { echo "the reading failed: $LOGS/read-$1.log"; exit 1; }
  echo "weights $3" >> $LOGS/read-$1.log
  say "$(grep "BERT184 $1 reads alone" $LOGS/read-$1.log | cut -c1-90)"
}
reads tiny tiny $PICK
reads mini mini mini-1e-4

python3 decide184.py --device $R/stage177/data/answers --device-edit $R/stage183/data/answers --gpt $R/stage176/data \
  --gpt-edit $R/stage183/data --bert $DATA --probes $R/stage159/data/edit-probes.jsonl --gold $GOLD $TRIAL \
  > $LOGS/decision.txt 2> $LOGS/decision.err || { echo "decide184.py failed: $LOGS/decision.err"; exit 1; }
cat $LOGS/decision.txt
if [ "${MX_SMALL:-0}" = 1 ]; then say "run184 small done"; else say "run184 done"; fi
