#!/bin/bash
# Stage 150 (named in README before the run): how much school the pointer needs.  The pointer of stage 146 (the form
# of seek-squad) is taught from scratch on an eighth, a quarter and a half of the school of real questions
# (teach150.py), every one by as many steps as seek-squad was taught by on the whole school; the three read the real
# questions (stage146/point146.py read, unchanged); the rules are applied (decide150.py).  The whole school is
# seek-squad of stage 146 itself: it is not taught again.
# Needs the kept states of stages 144 and 145 and the pointer seek-squad of stage 146 with its reading.
# A step that is done is not done again.
cd "$(dirname "$0")" || exit 1
mkdir -p logs data/heads data/ll
A=../stage145
B=../stage144
C=../stage146
FORM="--search --start 3 --prefix --relative"
[ -s $B/logs/choice.txt ] || { echo "stage 144 has not chosen a pointer"; exit 1; }
CHOSEN=$(tail -n 1 $B/logs/choice.txt)
[ -s $B/data/heads/$CHOSEN.pt ] || { echo "the pointer $CHOSEN of stage 144 is not there"; exit 1; }
for s in $A/data/states/squad-school $A/data/states/squad-valid $B/data/states/plain; do
  [ -e $s/done ] || { echo "the kept states $s are not there"; exit 1; }
done
[ -s $C/data/heads/seek-squad.pt ] && [ -s $C/data/ll/seek-squad.squad-valid.npy ] || { echo "seek-squad of stage 146 is not there"; exit 1; }

# three pointers taught at once, one thread each
export OMP_NUM_THREADS=1
teach() {  # teach NAME SHARE PASSES
  grep -q "TEACH150 teach done" logs/teach150-$1.log 2>/dev/null && return 0
  python3 teach150.py --counts $C/data/word-counts.npz --like $B/data/heads/$CHOSEN.pt $FORM \
    --plain $B/data/states/plain --school $A/data/states/squad-school --dev $A/data/states/squad-valid \
    --probes $A/data/school-probes.jsonl --share $2 --passes $3 --head data/heads/$1.pt > logs/teach150-$1.log 2>&1
}
teach eighth 0.125 8 &
teach quarter 0.25 4 &
teach half 0.5 2 &
wait
for name in eighth quarter half; do
  grep -q "TEACH150 teach done" logs/teach150-$name.log || exit 1
done

# the readings
for name in eighth quarter half; do
  grep -q "POINT146 .* reads " logs/read150-$name.log 2>/dev/null || python3 $C/point146.py read \
    --counts $C/data/word-counts.npz --states $A/data/states/squad-valid --head data/heads/$name.pt \
    --out data/ll/$name.squad-valid.npy > logs/read150-$name.log 2>&1 &
done
wait
for name in eighth quarter half; do
  grep -q "POINT146 .* reads " logs/read150-$name.log || exit 1
done
python3 decide150.py --part dev > logs/decision-dev.txt || exit 1
python3 decide150.py | tee logs/decision.txt
