#!/bin/bash
# Stage 165: the reference in a school where the place of a question says nothing.  GPT-2 small is taught by the
# teaching of stage 162 on shuf8 -- the first school text with the questions of every page in a random order, made
# again by text164.py of stage 164 -- and the epoch is kept by the dev half of the questions that stand alone
# (alone8 of stage 162).  It reads what the reference of stage 162 read: the questions alone, the layout of the
# school, the pages a search found (find8 of stage 156), the edited pages (edit8 of stage 159).  The steps can be
# repeated: what is done is not done again.
#
#   MX_GPT         the folder with gpt2
#   MX_GPT_PYTHON  a python with transformers
GPT=${MX_GPT:?the folder with gpt2}
GPTPY=${MX_GPT_PYTHON:?a python with transformers}
cd "$(dirname "$0")" || exit 1
R=..
SCHOOL=$R/stage145/data/school8
PROBES=$R/stage145/data/school-probes.jsonl
ALONE=$R/stage162/data
FIND=$R/stage156/data
EDIT=$R/stage159/data
DATA=data
LOGS=logs
SHA=8f3c5c0febd9f782b4aca7259d563c899f6a88584c64a48ae818e42b873d48e6
for f in "$GPT/gpt2/config.json" "$SCHOOL" "$PROBES" "$R/stage164/text164.py" \
         "$ALONE/alone8" "$ALONE/alone-probes.jsonl" "$ALONE/ll/five.alone.npy" \
         "$ALONE/gpt162.alone.jsonl" "$ALONE/gpt162.school.jsonl" "$ALONE/gpt162.find.jsonl" "$ALONE/gpt162.edit.jsonl" \
         "$FIND/find8" "$FIND/find-probes.jsonl" "$FIND/ll/five.find.npy" \
         "$EDIT/edit8" "$EDIT/edit-probes.jsonl" "$EDIT/ll/five.edit.npy"; do
  [ -s "$f" ] || { echo "$f is not there"; exit 1; }
done
"$GPTPY" -c "import transformers" || { echo "$GPTPY has no transformers"; exit 1; }
mkdir -p $DATA $LOGS || exit 1
say() { echo "$(date -u +%H:%M:%S) $*"; }

if ! [ -s $DATA/shuf8 ] || ! grep -q "^shuf8: " $LOGS/text165.log 2>/dev/null; then
  python3 -I $R/stage164/text164.py --school "$SCHOOL" --probes "$PROBES" --out $DATA > $LOGS/text165.log 2>&1 \
    || { echo "text164.py failed: $LOGS/text165.log"; exit 1; }
fi
echo "$SHA  $DATA/shuf8" | sha256sum -c --status || { echo "shuf8 is not the text of stage 164"; exit 1; }
say "the text is made: the same shuf8 as in stage 164"

if ! grep -q "TUNE165 done" $LOGS/tune165.log 2>/dev/null; then
  OMP_NUM_THREADS=4 "$GPTPY" -I tune165.py --model "$GPT/gpt2" --school $DATA/shuf8 \
    --dev $ALONE/alone8 $ALONE/alone-probes.jsonl taught --save $DATA/gpt165.pt --out $DATA --epochs 3 \
    --read alone $ALONE/alone8 $ALONE/alone-probes.jsonl taught any \
    --read school "$SCHOOL" "$PROBES" valid any \
    --read find $FIND/find8 $FIND/find-probes.jsonl taught all,valid \
    --read edit $EDIT/edit8 $EDIT/edit-probes.jsonl taught any >> $LOGS/tune165.log 2>&1
  grep -q "TUNE165 done" $LOGS/tune165.log || { echo "tune165.py failed: $LOGS/tune165.log"; exit 1; }
fi
say "the reference is taught and has read: $(grep "kept epoch" $LOGS/tune165.log | tail -n 1 | cut -c1-120)"

OMP_NUM_THREADS=4 python3 decide165.py > $LOGS/decision.txt 2> $LOGS/decision.err \
  || { echo "decide165.py failed: $LOGS/decision.err"; exit 1; }
cat $LOGS/decision.txt
say "run165 done"
