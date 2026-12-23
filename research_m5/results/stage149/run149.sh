#!/bin/bash
# Stage 149 (named in README before the run): a reference that went to the same school.  GPT-2 small is taught on the
# taught part of the school of real questions of stage 145 -- the pages the pointers are taught on -- for three
# epochs, reads the dev half after each, and with the epoch the dev half chose reads the test half once
# (tune149.py); the rules are applied next to GPT-2 that was not taught and to the pointers of stages 145, 146 and,
# if it ran, 148 (decide149.py).
# Needs stage 145 done: its school8, school-probes.jsonl, readings of GPT-2 and of the pointers.
# MX_GPT: the folder with gpt2; MX_GPT_PYTHON: a python with transformers.  A step that is done is not done again.
GPT=${MX_GPT:?the folder with gpt2}
GPTPY=${MX_GPT_PYTHON:?a python with transformers}
cd "$(dirname "$0")" || exit 1
mkdir -p logs data
A=../stage145
[ -s $A/data/school8 ] && [ -s $A/data/school-probes.jsonl ] || { echo "the school of stage 145 is not there"; exit 1; }
grep -q "^  A: " $A/logs/decision.txt 2>/dev/null || { echo "stage 145 is not done"; exit 1; }
export OMP_NUM_THREADS=4
grep -q "TUNE149 gpt2 done" logs/tune149-gpt2.log 2>/dev/null || "$GPTPY" -I tune149.py --model "$GPT/gpt2" \
  --data $A/data --out data/gpt149-gpt2.jsonl --epochs 3 > logs/tune149-gpt2.log 2>&1 || exit 1
python3 decide149.py --part dev > logs/decision-dev.txt || exit 1
python3 decide149.py | tee logs/decision.txt
