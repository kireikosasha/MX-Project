#!/bin/bash
# Stage 200: the breadth of a small reader that has read much.  The two small BERTs stage 184 taught on the questions
# of the school of the device read the five other sets of stage 188 (its two texts, a question alone under its
# paragraph), the program is bert184.py of stage 184, nothing is taught.  decide200.py scores the answers by the
# rules of SQuAD next to the answers stage 188 kept (the device, GPT-2 small) and reads the rules of README.
# Stage 184 has to be done: its weights and its answers at home are read.  The steps can be repeated.
#
#   MX_BERT      the folder with tiny/ and mini/: config.json, vocab.txt and the pre-trained weights of each
#   MX_PY        a python with transformers
#   MX_SMALL=1   a trial: the first 60 questions of the dev part of each text; data-small and logs-small; no rule
BERT=${MX_BERT:?the folder with the pre-trained models}
PY=${MX_PY:?a python with transformers}
cd "$(dirname "$0")" || exit 1
R=..
O1="$R/stage188/data/other8-1 $R/stage188/data/other-probes-1.jsonl"
O2="$R/stage188/data/other8-2 $R/stage188/data/other-probes-2.jsonl"
WANT1=4deb2b9b0f44054ac4455c771f3b2bab80141063b192397a90078dd1201da0b4
WANT2=d7d73f6c3005de3ad747f66d6e2fa71edeae8f100df2dfaf1801473137a4a20b
if [ "${MX_SMALL:-0}" = 1 ]; then
  DATA=data-small; LOGS=logs-small; FEW="--some 60 --part dev"; TRIAL="--trial"
else
  DATA=data; LOGS=logs; FEW=""; TRIAL=""
fi
# the weights of the smaller model stage 184 kept (the rate its dev half liked)
PICK=$(grep "^weights " $R/stage184/logs/read-tiny.log 2>/dev/null | tail -1 | cut -d" " -f2)
[ -n "$PICK" ] || { echo "stage 184 has not said which weights of the smaller model it kept"; exit 1; }
for f in $O1 $O2 $R/stage184/data/$PICK.pt $R/stage184/data/mini-1e-4.pt $R/stage184/data/bert184.tiny.alone.jsonl \
         $R/stage184/data/bert184.mini.alone.jsonl $R/stage188/data/answers/blind.o1.jsonl \
         $R/stage188/data/answers/blind.o2.jsonl $R/stage188/data/gpt176.o1.jsonl $R/stage188/data/gpt176.o2.jsonl \
         $R/stage188/data/gold.json $R/stage175/data/gold.json $R/stage177/data/answers/blind.alone.jsonl \
         $R/stage176/data/gpt176.alone.jsonl "$BERT/tiny/config.json" "$BERT/tiny/vocab.txt" \
         "$BERT/mini/config.json" "$BERT/mini/vocab.txt"; do
  [ -s "$f" ] || { echo "$f is not there"; exit 1; }
done
[ "$(sha256sum $R/stage188/data/other8-1 | cut -d" " -f1)" = $WANT1 ] \
  && [ "$(sha256sum $R/stage188/data/other8-2 | cut -d" " -f1)" = $WANT2 ] \
  || { echo "the texts are not the texts of stage 188"; exit 1; }
mkdir -p $DATA $LOGS || exit 1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4
say() { echo "$(date -u +%H:%M:%S) $*"; }

reads() {  # reads NAME MODEL WEIGHTS
  grep -q "BERT184 read done" $LOGS/read-$1.log 2>/dev/null && grep -q "weights $3\$" $LOGS/read-$1.log \
    && [ -s $DATA/bert184.$1.o1.jsonl ] && [ -s $DATA/bert184.$1.o2.jsonl ] && return 0
  "$PY" -I $R/stage184/bert184.py read --model "$BERT/$2" --weights $R/stage184/data/$3.pt --name $1 --out $DATA \
    $FEW --read o1 $O1 --read o2 $O2 > $LOGS/read-$1.log 2>&1
  grep -q "BERT184 read done" $LOGS/read-$1.log || { echo "the reading failed: $LOGS/read-$1.log"; exit 1; }
  echo "weights $3" >> $LOGS/read-$1.log
  grep "BERT184 $1 reads o" $LOGS/read-$1.log | cut -c1-100 | while read -r line; do say "$line"; done
}
reads tiny tiny $PICK
reads mini mini mini-1e-4

python3 decide200.py --bert $DATA --home $R/stage184/data --device $R/stage188/data/answers \
  --reference $R/stage188/data --device-home $R/stage177/data/answers/blind.alone.jsonl \
  --reference-home $R/stage176/data/gpt176.alone.jsonl \
  --probes $R/stage188/data/other-probes-1.jsonl $R/stage188/data/other-probes-2.jsonl \
  --gold-other $R/stage188/data/gold.json --gold $R/stage175/data/gold.json $TRIAL \
  > $LOGS/decision.txt 2> $LOGS/decision.err || { echo "decide200.py failed: $LOGS/decision.err"; exit 1; }
cat $LOGS/decision.txt
if [ "${MX_SMALL:-0}" = 1 ]; then say "run200 small done"; else say "run200 done"; fi
