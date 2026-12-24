#!/bin/bash
# Stage 154 (named in README before the run): the second reader that reads more.  On top of whole-3 of stage 151 the
# second reader of stage 148 (stage148/point148.py, unchanged) is taught in the same three school texts as again-more
# of stage 151, from what stage 151 kept of the first reading, in four more forms:
#   look-more   every word of the run looks at the first 24 words of the question (--attend 24);
#   wide-more   128 units instead of 64 (--hidden 128);
#   wide-look   both;
#   long-more   the reader of again-more itself with three times the rounds (18 instead of 6).
# Each reads the real questions and the taught pages of the school of stage 145; the one the dev half likes most
# reads the test of enwik8; the rules are applied (decide154.py).
# The kept states of plain text and of the test of enwik8 were removed after stage 151; they are made again as
# stage 144 made them (stage144/states144.py, unchanged, the same arguments), and the first reading that stage 151
# kept of plain text is checked against the new states (same154.py).
# Needs the kept states of stages 145 and 151, the kept first readings of stage 151 (data/cache), whole-3 and
# again-more of stage 151 with their readings.  MX_ENWIK8: enwik8.  A step that is done is not done again.
# A trial of the whole script at a small size: MX_DATA=data-small MX_LOGS=logs-small MX_BLOCKS=40 MX_EPOCHS=1
# MX_ONLY_DEV=1 (the taught pages and the test of enwik8 are not read then; long-more gets three rounds).
E8=${MX_ENWIK8:?the path of enwik8}
DATA=${MX_DATA:-data}
LOGS=${MX_LOGS:-logs}
BLOCKS=${MX_BLOCKS:-0}
EPOCHS=${MX_EPOCHS:-6}
LONG=$((3 * EPOCHS))
NAMES="look-more wide-more wide-look long-more"
THREADS=${MX_THREADS:-4}
cd "$(dirname "$0")" || exit 1
case "$DATA:$LOGS" in data:logs|data-small:logs-small) ;; *) echo "unknown folders $DATA $LOGS"; exit 1;; esac
mkdir -p $LOGS $DATA/heads $DATA/ll
KEEP=../stage124/data/models/enwik8__rotate124-foreign-s256-depth2-dm-256-e33.keep
MEM=../stage114/data/cache-standard
LIB=../stage123/data/cache-foreign
A=../stage145
B=../stage144
C=../stage146
Q=../stage148
W=../stage151
COUNTS=$C/data/word-counts.npz
FIRST=$W/data/heads/whole-3.pt
V=$A/data/states/squad-valid
T=$A/data/states/squad-school
PLAIN=$B/data/states/plain
P8=$B/data/states/enwik8-test
for s in $T $V $W/data/states/school-2 $W/data/states/school-3; do
  [ -e $s/done ] || { echo "the kept states $s are not there"; exit 1; }
done
for f in $FIRST $W/data/heads/again-more.pt $COUNTS $A/data/school-probes.jsonl $KEEP $MEM/meta.json \
         $W/data/ll/again-more.squad-valid.npy $W/data/ll/again-more.squad-school.npy \
         $W/data/ll/again-more.enwik8-test.npy; do
  [ -s $f ] || { echo "$f is not there"; exit 1; }
done
MS="$T $W/data/states/school-2 $W/data/states/school-3"
MC="$W/data/cache/squad-school.npz $W/data/cache/school-2.npz $W/data/cache/school-3.npz"
for f in $MC $W/data/cache/plain.npz $W/data/cache/squad-valid.npz; do
  [ -s $f ] || { echo "the kept first reading $f is not there"; exit 1; }
done

# the states of plain text and of the test of enwik8, made again as stage 144 made them
mkdir -p $B/data/states
export OMP_NUM_THREADS=4
states() {  # states NAME ARGS...
  local name=$1
  shift
  [ -e $B/data/states/$name/done ] && return 0
  python3 $B/states144.py --keep $KEEP --out $B/data/states/$name "$@" >> $LOGS/states154.log 2>&1
  [ -e $B/data/states/$name/done ]
}
states plain --text "$E8" --cache $MEM --foreign $LIB --piece 24 --size 8 || { echo "the states of plain text failed"; exit 1; }
if [ "${MX_ONLY_DEV:-0}" != 1 ]; then
  states enwik8-test --text "$E8" --cache $MEM --foreign $LIB --split test || { echo "the states of the test failed"; exit 1; }
fi
export OMP_NUM_THREADS=1
grep -q "the first reading is the same" $LOGS/same.txt 2>/dev/null || python3 same154.py --first $FIRST \
  --counts $COUNTS --states $PLAIN --cache $W/data/cache/plain.npz --share 0.3 > $LOGS/same.txt 2>&1 \
  || { echo "the new states of plain text do not give the first reading of stage 151: $LOGS/same.txt"; exit 1; }

# the second readers, one after the other (what is kept of the schools takes memory)
TRIAL=""
[ "$BLOCKS" != 0 ] && TRIAL="--blocks $BLOCKS"
export OMP_NUM_THREADS=$THREADS
again() {  # again NAME FLAGS...
  local name=$1
  shift
  grep -q "POINT148 teach done" $LOGS/teach154-$name.log 2>/dev/null && [ -s $DATA/heads/$name.pt ] && return 0
  python3 $Q/point148.py teach --first $FIRST --counts $COUNTS --raw --out $DATA/heads/$name.pt \
    --plain $PLAIN --plain-cache $W/data/cache/plain.npz --dev $V --dev-cache $W/data/cache/squad-valid.npz \
    --probes $A/data/school-probes.jsonl --school $MS --school-cache $MC --epochs $EPOCHS $TRIAL "$@" \
    > $LOGS/teach154-$name.log 2>&1
  grep -q "POINT148 teach done" $LOGS/teach154-$name.log
}
again look-more --attend 24 || { echo "look-more failed"; exit 1; }
again wide-more --hidden 128 || { echo "wide-more failed"; exit 1; }
again wide-look --hidden 128 --attend 24 || { echo "wide-look failed"; exit 1; }
again long-more --epochs $LONG || { echo "long-more failed"; exit 1; }  # the later --epochs is the one that counts
python3 decide154.py --data $DATA --choose > $LOGS/choice.txt || exit 1
BEST=$(tail -n 1 $LOGS/choice.txt)
case "$BEST" in look-more|wide-more|wide-look|long-more) ;; *) echo "no reader is chosen"; exit 1;; esac

# the readings: the real questions, the taught pages of the school of stage 145, the test of enwik8
export OMP_NUM_THREADS=1
read2() {  # read2 NAME STATES TEXT
  grep -q "POINT148 .* reads " $LOGS/read154-$1-$3.log 2>/dev/null && [ -s $DATA/ll/$1.$3.npy ] && return 0
  python3 $Q/point148.py read --first $FIRST --again $DATA/heads/$1.pt --counts $COUNTS --states $2 \
    --out $DATA/ll/$1.$3.npy > $LOGS/read154-$1-$3.log 2>&1
}
for name in $NAMES; do
  read2 $name $V squad-valid &
done
wait
for name in $NAMES; do
  grep -q "POINT148 .* reads " $LOGS/read154-$name-squad-valid.log || exit 1
done
if [ "${MX_ONLY_DEV:-0}" = 1 ]; then
  python3 decide154.py --data $DATA --part dev | tee $LOGS/decision-dev.txt
  exit ${PIPESTATUS[0]}
fi
for pair in "look-more wide-more" "wide-look long-more"; do  # two at a time: a reading of the school takes 2.5 GB
  for name in $pair; do
    read2 $name $T squad-school &
  done
  wait
done
read2 $BEST $P8 enwik8-test
for name in $NAMES; do
  grep -q "POINT148 .* reads " $LOGS/read154-$name-squad-school.log || exit 1
done
grep -q "POINT148 .* reads " $LOGS/read154-$BEST-enwik8-test.log || exit 1
python3 decide154.py --data $DATA --part dev > $LOGS/decision-dev.txt || exit 1
python3 decide154.py --data $DATA | tee $LOGS/decision.txt
exit ${PIPESTATUS[0]}
