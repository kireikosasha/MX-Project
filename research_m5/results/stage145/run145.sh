#!/bin/bash
# Stage 145 (named in README before the run): a school of real questions for the pointer.  The text of the school
# (text145.py: paragraphs of SQuAD with their questions), its features from the memory of enwik8
# (stage139/prepare139.py, unchanged), the tables of the library for the contexts it asks (stage134/build134.py,
# unchanged, five processes), the states of the cell kept once (stage144/states144.py, unchanged), GPT-2 on the same
# pages (gpt145.py), two pointers of the form stage 144 chose taught from scratch (point145.py): squad -- in the school
# of real questions, both -- in it and in the school of stage 142; they and the pointer of stage 144 are read
# (stage144/point144.py, unchanged); the rules are applied (decide145.py).
# Needs the kept states and the pointers of stage 144 (../stage144/data/states, heads; logs/choice.txt).
# MX_ENWIK8, MX_ENWIK9, MX_MORE: enwik8, enwik9 and the cleaned new pages of stage 131; MX_SQUAD: the folder with
# train-v1.1.json and dev-v1.1.json; MX_GPT: the folder with gpt2 and gpt2-medium; MX_GPT_PYTHON: a python with
# transformers.  A step that is done is not done again.
E8=${MX_ENWIK8:?the path of enwik8}
E9=${MX_ENWIK9:?the path of enwik9}
MORE=${MX_MORE:?the path of the cleaned new pages of stage 131}
SQUAD=${MX_SQUAD:?the folder with train-v1.1.json and dev-v1.1.json}
GPT=${MX_GPT:?the folder with gpt2 and gpt2-medium}
GPTPY=${MX_GPT_PYTHON:?a python with transformers}
cd "$(dirname "$0")" || exit 1
mkdir -p logs data/states data/heads data/ll
KEEP=../stage124/data/models/enwik8__rotate124-foreign-s256-depth2-dm-256-e33.keep
MEM=../stage114/data/cache-standard
B=../stage144
[ -s $B/logs/choice.txt ] || { echo "stage 144 has not chosen a pointer"; exit 1; }
CHOSEN=$(tail -n 1 $B/logs/choice.txt)
[ -s $B/data/heads/$CHOSEN.pt ] || { echo "the pointer $CHOSEN of stage 144 is not there"; exit 1; }
for s in school dev plain facts-test facts-valid enwik8-test; do
  [ -e $B/data/states/$s/done ] || { echo "the kept states $s of stage 144 are not there"; exit 1; }
done

grep -q "^school8: " logs/text145.log 2>/dev/null || python3 -I text145.py --train "$SQUAD/train-v1.1.json" \
  --dev "$SQUAD/dev-v1.1.json" --enwik8 "$E8" --taken ../stage139/data/probes.jsonl --out data > logs/text145.log 2>&1 || exit 1
grep -q "ready: " logs/prepare145.log 2>/dev/null || OMP_NUM_THREADS=4 python3 ../stage139/prepare139.py \
  --text data/school8 --enwik8 "$E8" --source $MEM --pairs-from $KEEP --cache data/cache-school \
  > logs/prepare145.log 2>&1 || exit 1
if ! [ -e data/tables/done ]; then
  for k in 8 12 16 24 32; do
    OMP_NUM_THREADS=1 python3 ../stage134/build134.py --enwik8 data/school8 --enwik9 "$E9" --more "$MORE" \
      --out data/tables --orders $k --sizes 900 > logs/build-$k.log 2>&1 &
  done
  wait
  for k in 8 12 16 24 32; do grep -q "build134 done" logs/build-$k.log || exit 1; done
  touch data/tables/done
fi

# the cell reads the school once
export OMP_NUM_THREADS=4
for pair in squad-school:test squad-valid:valid; do
  python3 $B/states144.py --keep $KEEP --out data/states/${pair%%:*} --text data/school8 --cache data/cache-school \
    --foreign data/tables/size-08115 --split ${pair##*:} >> logs/states145.log 2>&1 || exit 1
done

# the reference: GPT-2 on the same pages
for m in gpt2 gpt2-medium; do
  grep -q "GPT145 $m done" logs/gpt145-$m.log 2>/dev/null || "$GPTPY" -I gpt145.py --model "$GPT/$m" \
    > logs/gpt145-$m.log 2>&1 || exit 1
done

# two pointers taught at once, two threads each
export OMP_NUM_THREADS=2
teach() {  # teach NAME ARGS...
  local name=$1
  shift
  grep -q "POINT145 teach done" logs/teach145-$name.log 2>/dev/null && return 0
  python3 point145.py teach --like $B/data/heads/$CHOSEN.pt --plain $B/data/states/plain --head data/heads/$name.pt \
    "$@" > logs/teach145-$name.log 2>&1
}
teach squad --school data/states/squad-school --dev data/states/squad-valid --probes data/school-probes.jsonl &
teach both --school data/states/squad-school $B/data/states/school --dev data/states/squad-valid $B/data/states/dev \
  --probes data/school-probes.jsonl ../stage142/data/school-probes.jsonl &
wait
for name in squad both; do
  grep -q "POINT145 teach done" logs/teach145-$name.log || exit 1
done

# the readings: the real questions by three pointers, then the texts of stage 144 by the two new ones
export OMP_NUM_THREADS=1
reading() {  # reading NAME HEAD STATES TEXT
  grep -q "POINT144 .* reads " logs/read145-$1-$4.log 2>/dev/null && return 0
  python3 $B/point144.py read --states $3 --head $2 --out data/ll/$1.$4.npy > logs/read145-$1-$4.log 2>&1
}
reading t-rex $B/data/heads/$CHOSEN.pt data/states/squad-valid squad-valid &
reading squad data/heads/squad.pt data/states/squad-valid squad-valid &
reading both data/heads/both.pt data/states/squad-valid squad-valid &
wait
for text in facts-test facts-valid enwik8-test; do
  for name in squad both; do
    reading $name data/heads/$name.pt $B/data/states/$text $text &
  done
done
wait
grep -q "POINT144 .* reads " logs/read145-t-rex-squad-valid.log || exit 1
for text in squad-valid facts-test facts-valid enwik8-test; do
  for name in squad both; do
    grep -q "POINT144 .* reads " logs/read145-$name-$text.log || exit 1
  done
done
python3 decide145.py --part dev > logs/decision-dev.txt || exit 1
python3 decide145.py | tee logs/decision.txt
