#!/bin/bash
# Stage 157 (named in README): a reference with no page.  GPT-2 small is taught the questions of the school of real
# questions with their answers and no paragraphs (tune157.py: the teaching of stage 149, unchanged) and answers the
# questions of the valid megabyte from its weights; the rule is decided by decide157.py.
#   MX_GPT          the folder with gpt2
#   MX_GPT_PYTHON   a python with transformers
GPT=${MX_GPT:?the folder with gpt2}
GPTPY=${MX_GPT_PYTHON:?a python with transformers}
cd "$(dirname "$0")" || exit 1
mkdir -p logs data
A=../stage145
[ -s $A/data/school8 ] && [ -s $A/data/school-probes.jsonl ] || { echo "the school of stage 145 is not there"; exit 1; }
export OMP_NUM_THREADS=4
grep -q "TUNE149 gpt2 done" logs/tune157-gpt2.log 2>/dev/null || "$GPTPY" -I tune157.py --model "$GPT/gpt2" \
  --data $A/data --out data/gpt157-gpt2.jsonl --epochs 3 > logs/tune157-gpt2.log 2>&1 || exit 1
python3 decide157.py --part dev > logs/decision-dev.txt || exit 1
python3 decide157.py | tee logs/decision.txt
echo "$(date -u +%T) run157 done"
