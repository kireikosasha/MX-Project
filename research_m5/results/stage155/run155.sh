#!/bin/bash
# Stage 155 (named in README before the run and before the result of stage 154): more rounds for the first reading,
# the whole school for the second.
#   whole-6   the first reading of stage 151 (the form of seek-squad, all five school texts) taught from scratch by
#             six rounds instead of three (stage150/teach150.py, unchanged);
#   the first reading for the rest is the one of whole-3 and whole-6 the dev half likes more; what it gives is kept
#   for all five school texts, a piece of plain text and the real questions (stage148/point148.py collect);
#   five      the second reader in the form the dev half liked most in stage 154 (or the form of again-more of stage
#             151 if it liked none more), taught by reader155.py in all five school texts;
#   three     the same in the three texts of stages 151 and 154 -- only if the first reading is whole-6 (on whole-3
#             the reader of stage 154 or again-more is this control).
# All read the real questions and the taught pages of the school of stage 145; the one of five and three the dev half
# likes more reads the test of enwik8; the rules are applied (decide155.py).
# Needs the kept states of stages 144 (made again by stage 154), 145 and 151, whole-3 and again-more of stage 151
# with their readings, what stage 151 kept of the first reading, the readers of stage 154.
# A step that is done is not done again.
# A trial of the whole script at a small size: MX_DATA=data-small MX_LOGS=logs-small MX_BLOCKS=60 MX_ROUNDS=1
# MX_SHARE=0.05 MX_ONLY_DEV=1, and MX_FORCE_FIRST=whole-6 to go the way of the new first reading.
DATA=${MX_DATA:-data}
LOGS=${MX_LOGS:-logs}
BLOCKS=${MX_BLOCKS:-0}
ROUNDS=${MX_ROUNDS:-6}
SHARE=${MX_SHARE:-1.0}
THREADS=${MX_THREADS:-4}
cd "$(dirname "$0")" || exit 1
case "$DATA:$LOGS" in data:logs|data-small:logs-small) ;; *) echo "unknown folders $DATA $LOGS"; exit 1;; esac
mkdir -p $LOGS $DATA/heads $DATA/ll $DATA/cache
A=../stage145
B=../stage144
C=../stage146
Q=../stage148
W=../stage151
COUNTS=$C/data/word-counts.npz
FORM="--search --start 3 --prefix --relative"
V=$A/data/states/squad-valid
T=$A/data/states/squad-school
PLAIN=$B/data/states/plain
P8=$B/data/states/enwik8-test
[ -s $B/logs/choice.txt ] || { echo "stage 144 has not chosen a pointer"; exit 1; }
CHOSEN=$(tail -n 1 $B/logs/choice.txt)
[ -s $B/data/heads/$CHOSEN.pt ] || { echo "the pointer $CHOSEN of stage 144 is not there"; exit 1; }
SCHOOLS=$T
for n in 2 3 4 5; do
  SCHOOLS="$SCHOOLS $W/data/states/school-$n"
done
for s in $SCHOOLS $V $PLAIN; do
  [ -e $s/done ] || { echo "the kept states $s are not there"; exit 1; }
done
if [ "${MX_ONLY_DEV:-0}" != 1 ]; then
  [ -e $P8/done ] || { echo "the kept states $P8 are not there"; exit 1; }
fi
for f in $W/data/heads/whole-3.pt $W/data/heads/again-more.pt $COUNTS $A/data/school-probes.jsonl \
         $W/data/ll/whole-3.squad-valid.npy $W/data/ll/again-more.squad-valid.npy \
         $W/data/ll/again-more.squad-school.npy $W/data/ll/again-more.enwik8-test.npy; do
  [ -s $f ] || { echo "$f is not there"; exit 1; }
done
TRIAL=""
[ "$BLOCKS" != 0 ] && TRIAL="--blocks $BLOCKS"
FORCE=""
[ -n "${MX_FORCE_FIRST:-}" ] && FORCE="--force-first $MX_FORCE_FIRST"

# the first reading by six rounds
export OMP_NUM_THREADS=$THREADS
grep -q "TEACH150 teach done" $LOGS/teach155-whole-6.log 2>/dev/null && [ -s $DATA/heads/whole-6.pt ] || \
  python3 ../stage150/teach150.py --counts $COUNTS --like $B/data/heads/$CHOSEN.pt $FORM --plain $PLAIN \
    --school $SCHOOLS --dev $V --probes $A/data/school-probes.jsonl --epochs $ROUNDS $TRIAL \
    --head $DATA/heads/whole-6.pt > $LOGS/teach155-whole-6.log 2>&1
grep -q "TEACH150 teach done" $LOGS/teach155-whole-6.log || { echo "whole-6 failed"; exit 1; }
python3 decide155.py --data $DATA --first $FORCE > $LOGS/first.txt || exit 1
BEST=$(tail -n 1 $LOGS/first.txt)
case "$BEST" in
  whole-3) HEAD=$W/data/heads/whole-3.pt;;
  whole-6) HEAD=$DATA/heads/whole-6.pt;;
  *) echo "no first reading is chosen"; exit 1;;
esac

# what the chosen first reading gives, kept once for every text (for whole-3 stage 151 kept five of the seven)
export OMP_NUM_THREADS=1
if [ "$BEST" = whole-3 ]; then
  for text in squad-school school-2 school-3 plain squad-valid; do
    [ -s $W/data/cache/$text.npz ] || { echo "the kept first reading of $text is not there"; exit 1; }
    [ -e $DATA/cache/$text.npz ] || ln -s ../../$W/data/cache/$text.npz $DATA/cache/$text.npz
  done
fi
if [ "$BEST" = whole-6 ] && [ "$DATA" = data ] && [ ! -s $DATA/cache/school-5.npz ]; then
  free=$(df --output=avail -BG . | tail -1 | tr -dc 0-9)
  if [ "$free" -lt 7 ] && [ -d $W/data/cache ]; then
    # the disk is short: what stage 151 kept of the first reading of whole-3 is removed (it can be collected again)
    python3 -c 'import shutil
shutil.rmtree("../stage151/data/cache")' || exit 1
    echo "the kept first reading of whole-3 is removed: $free GB of disk were left"
  fi
fi
collect() {  # collect TEXT STATES [--share S]
  local text=$1 states=$2
  shift 2
  [ -L $DATA/cache/$text.npz ] && [ -s $DATA/cache/$text.npz ] && return 0  # kept by stage 151
  grep -q "POINT148 collect " $LOGS/collect155-$text.log 2>/dev/null && [ -s $DATA/cache/$text.npz ] && return 0
  python3 $Q/point148.py collect --first $HEAD --counts $COUNTS --states $states --out $DATA/cache/$text.npz "$@" \
    > $LOGS/collect155-$text.log 2>&1
  grep -q "POINT148 collect " $LOGS/collect155-$text.log
}
collect squad-school $T --share $SHARE &
one=$!
collect school-2 $W/data/states/school-2 --share $SHARE &
two=$!
collect school-3 $W/data/states/school-3 --share $SHARE &
wait $one $two $! || true
collect school-4 $W/data/states/school-4 --share $SHARE &
one=$!
collect school-5 $W/data/states/school-5 --share $SHARE &
wait $one $! || true
collect plain $PLAIN --share 0.3 &
one=$!
collect squad-valid $V &
wait $one $! || true
for text in squad-school school-2 school-3 school-4 school-5 plain squad-valid; do
  [ -s $DATA/cache/$text.npz ] || { echo "the first reading of $text is not kept"; exit 1; }
done

# the second readers: the form the dev half liked most in stage 154, in all five texts and (on whole-6) in three
python3 decide155.py --data $DATA --form > $LOGS/form.txt || exit 1
read -r FORM_OF HIDDEN ATTEND EPOCHS <<< "$(tail -n 1 $LOGS/form.txt)"
case "$FORM_OF" in again-more|look-more|wide-more|wide-look|long-more) ;; *) echo "no form is chosen"; exit 1;; esac
[ "$BLOCKS" != 0 ] && EPOCHS=$((EPOCHS / 6))  # a trial
export OMP_NUM_THREADS=$THREADS
teach() {  # teach NAME TEXTS...
  local name=$1 states="" caches="" text
  shift
  grep -q "READER153 teach done" $LOGS/teach155-$name.log 2>/dev/null && [ -s $DATA/heads/$name.pt ] && return 0
  for text in "$@"; do
    case "$text" in squad-school) states="$states $T";; *) states="$states $W/data/states/$text";; esac
    caches="$caches $DATA/cache/$text.npz"
  done
  python3 reader155.py --first $HEAD --counts $COUNTS --school $states --school-cache $caches --plain $PLAIN \
    --plain-cache $DATA/cache/plain.npz --dev $V --dev-cache $DATA/cache/squad-valid.npz \
    --probes $A/data/school-probes.jsonl --out $DATA/heads/$name.pt --hidden $HIDDEN --attend $ATTEND \
    --epochs $EPOCHS --device cpu $TRIAL > $LOGS/teach155-$name.log 2>&1
  grep -q "READER153 teach done" $LOGS/teach155-$name.log
}
NAMES=five
teach five squad-school school-2 school-3 school-4 school-5 || { echo "five failed"; exit 1; }
if [ "$BEST" = whole-6 ]; then
  NAMES="three five"
  teach three squad-school school-2 school-3 || { echo "three failed"; exit 1; }
fi
python3 decide155.py --data $DATA --choose > $LOGS/choice.txt || exit 1
TOP=$(tail -n 1 $LOGS/choice.txt)
case "$TOP" in three|five) ;; *) echo "no reader is chosen"; exit 1;; esac

# the readings: the real questions, the taught pages of the school of stage 145, the test of enwik8
export OMP_NUM_THREADS=1
read1() {  # read1 STATES TEXT: whole-6 alone
  grep -q "POINT146 .* reads " $LOGS/read155-whole-6-$2.log 2>/dev/null && [ -s $DATA/ll/whole-6.$2.npy ] && return 0
  python3 $C/point146.py read --counts $COUNTS --states $1 --head $DATA/heads/whole-6.pt --out $DATA/ll/whole-6.$2.npy \
    > $LOGS/read155-whole-6-$2.log 2>&1
  grep -q "POINT146 .* reads " $LOGS/read155-whole-6-$2.log
}
read2() {  # read2 NAME STATES TEXT: both readings
  grep -q "POINT148 .* reads " $LOGS/read155-$1-$3.log 2>/dev/null && [ -s $DATA/ll/$1.$3.npy ] && return 0
  python3 $Q/point148.py read --first $HEAD --again $DATA/heads/$1.pt --counts $COUNTS --states $2 \
    --out $DATA/ll/$1.$3.npy > $LOGS/read155-$1-$3.log 2>&1
  grep -q "POINT148 .* reads " $LOGS/read155-$1-$3.log
}
read1 $V squad-valid &
pids=$!
for name in $NAMES; do
  read2 $name $V squad-valid &
  pids="$pids $!"
done
ok=1
for pid in $pids; do
  wait $pid || ok=0
done
[ $ok = 1 ] || { echo "a reading of the real questions failed"; exit 1; }
if [ "${MX_ONLY_DEV:-0}" = 1 ]; then
  python3 decide155.py --data $DATA --part dev | tee $LOGS/decision-dev.txt
  exit ${PIPESTATUS[0]}
fi
read1 $T squad-school &
pids=$!
for name in $NAMES; do
  read2 $name $T squad-school &
  pids="$pids $!"
done
ok=1
for pid in $pids; do
  wait $pid || ok=0
done
[ $ok = 1 ] || { echo "a reading of the taught pages failed"; exit 1; }
read2 $TOP $P8 enwik8-test || { echo "the reading of the test of enwik8 failed"; exit 1; }
python3 decide155.py --data $DATA --part dev > $LOGS/decision-dev.txt || exit 1
python3 decide155.py --data $DATA | tee $LOGS/decision.txt
exit ${PIPESTATUS[0]}
