#!/bin/bash
# Stage 151 (named in README before the run): the whole school of real questions.  The pages of the training set of
# SQuAD that did not go into the school of stage 145 are put into more school texts (text151.py); the tables of the
# library for the contexts they ask are counted in one pass for all of them (build151.py over stage134/build134.py,
# unchanged); each text gets its features from the memory of enwik8 (stage139/prepare139.py, unchanged) and the
# states of the cell are kept (stage144/states144.py, unchanged).  The pointer of stage 146 (the form of seek-squad)
# is taught from scratch in all the schools together by stage150/teach150.py, unchanged: whole-1 by one pass over
# them, whole-3 by three.  On top of the one the dev half likes more the second reader of stage 148
# (stage148/point148.py, unchanged) is taught twice: again-one in the school of stage 145 alone, again-more in it and
# in the first two of the new texts (what is kept of more texts does not fit the memory).  All of them read the real
# questions, the taught pages of the school of stage 145 and the test of enwik8; the rules are applied (decide151.py).
# Needs the kept states of stages 144 and 145, seek-squad of stage 146 and again-squad of stage 148 with their
# readings.  MX_ENWIK8, MX_ENWIK9, MX_MORE: enwik8, enwik9 and the cleaned new pages of stage 131; MX_SQUAD: the
# folder with train-v1.1.json and dev-v1.1.json.  A step that is done is not done again.
# A trial of the whole script at a small size: MX_DATA=data-small MX_LOGS=logs-small MX_FILES=1 MX_BLOCKS=60
# MX_SHARE=0.05 MX_ONLY_DEV=1 (and a small file as MX_MORE).
E8=${MX_ENWIK8:?the path of enwik8}
E9=${MX_ENWIK9:?the path of enwik9}
MORE=${MX_MORE:?the path of the cleaned new pages of stage 131}
SQUAD=${MX_SQUAD:?the folder with train-v1.1.json and dev-v1.1.json}
DATA=${MX_DATA:-data}
LOGS=${MX_LOGS:-logs}
FILES=${MX_FILES:-0}
BLOCKS=${MX_BLOCKS:-0}
SHARE=${MX_SHARE:-1.0}
cd "$(dirname "$0")" || exit 1
case "$DATA:$LOGS" in data:logs|data-small:logs-small) ;; *) echo "unknown folders $DATA $LOGS"; exit 1;; esac
mkdir -p $LOGS $DATA/states $DATA/heads $DATA/ll $DATA/cache
KEEP=../stage124/data/models/enwik8__rotate124-foreign-s256-depth2-dm-256-e33.keep
MEM=../stage114/data/cache-standard
A=../stage145
B=../stage144
C=../stage146
Q=../stage148
COUNTS=$C/data/word-counts.npz
FORM="--search --start 3 --prefix --relative"
V=$A/data/states/squad-valid
T=$A/data/states/squad-school
P8=$B/data/states/enwik8-test
[ -s $B/logs/choice.txt ] || { echo "stage 144 has not chosen a pointer"; exit 1; }
CHOSEN=$(tail -n 1 $B/logs/choice.txt)
[ -s $B/data/heads/$CHOSEN.pt ] || { echo "the pointer $CHOSEN of stage 144 is not there"; exit 1; }
for s in $T $V $B/data/states/plain $P8; do
  [ -e $s/done ] || { echo "the kept states $s are not there"; exit 1; }
done
[ -s $A/data/school8 ] && [ -s $A/data/school-probes.jsonl ] || { echo "the school of stage 145 is not there"; exit 1; }
[ -s $C/data/heads/seek-squad.pt ] && [ -s $C/data/ll/seek-squad.squad-valid.npy ] && [ -s $COUNTS ] \
  || { echo "seek-squad of stage 146 is not there"; exit 1; }
[ -s $Q/data/heads/again-squad.pt ] && [ -s $Q/data/ll/again-squad.squad-valid.npy ] \
  || { echo "again-squad of stage 148 is not there"; exit 1; }

# the texts of the new schools
grep -q "^more schools: " $LOGS/text151.log 2>/dev/null || python3 -I text151.py --train "$SQUAD/train-v1.1.json" \
  --dev "$SQUAD/dev-v1.1.json" --taken ../stage139/data/probes.jsonl --school $A/data/school8 \
  --probes $A/data/school-probes.jsonl --files $FILES --out $DATA > $LOGS/text151.log 2>&1 || exit 1
NUMS=$(grep -o "^school8-[0-9]*" $LOGS/text151.log | sed 's/school8-//')
[ -n "$NUMS" ] || { echo "no new school text"; exit 1; }
SCHOOLS=$T
NEED=""
for n in $NUMS; do
  SCHOOLS="$SCHOOLS $DATA/states/school-$n"
  [ -e $DATA/states/school-$n/done ] || NEED="$NEED $n"
done

if [ -n "$NEED" ]; then
  # the tables of the library for all the new texts: one pass, an order a process; three and then two at a time (five
  # at a time did not fit the memory in stage 145); an order that did not end is counted again, alone
  if ! [ -e $DATA/tables/done ]; then
    FIRST=""
    ALSO=""
    for n in $NUMS; do
      if [ -z "$FIRST" ]; then FIRST=$DATA/school8-$n; else ALSO="$ALSO $DATA/school8-$n"; fi
    done
    build() {  # build ORDER
      grep -q "build134 done" $LOGS/build-$1.log 2>/dev/null && return 0
      OMP_NUM_THREADS=1 python3 build151.py --also $ALSO -- --enwik8 $FIRST --enwik9 "$E9" --more "$MORE" \
        --out $DATA/tables --orders $1 --sizes 99999 > $LOGS/build-$1.log 2>&1
    }
    build 16 &
    build 24 &
    build 32 &
    wait
    build 8 &
    build 12 &
    wait
    for k in 8 12 16 24 32; do build $k; done
    for k in 8 12 16 24 32; do grep -q "build134 done" $LOGS/build-$k.log || exit 1; done
    touch $DATA/tables/done
  fi
  FOREIGN=$(ls -d $DATA/tables/size-* | tail -n 1)
  [ -s $FOREIGN/bytes.txt ] || { echo "no tables of the library"; exit 1; }

  # a text at a time: its features from the memory of enwik8, the states of the cell on its pages, and the features
  # (2.4 GB) are removed
  for n in $NEED; do
    OMP_NUM_THREADS=4 python3 ../stage139/prepare139.py --text $DATA/school8-$n --enwik8 "$E8" --source $MEM \
      --pairs-from $KEEP --cache $DATA/cache-school-$n > $LOGS/prepare151-$n.log 2>&1 || exit 1
    OMP_NUM_THREADS=4 python3 $B/states144.py --keep $KEEP --out $DATA/states/school-$n --text $DATA/school8-$n \
      --cache $DATA/cache-school-$n --foreign $FOREIGN --split test > $LOGS/states151-$n.log 2>&1 || exit 1
    [ -e $DATA/states/school-$n/done ] || exit 1
    python3 -c 'import shutil, sys
d, n = sys.argv[1], int(sys.argv[2])
assert d in ("data", "data-small") and 2 <= n <= 9
shutil.rmtree("%s/cache-school-%d" % (d, n))' $DATA $n || exit 1
  done
  # the tables are not needed any more (they can be counted again)
  python3 -c 'import shutil, sys
d = sys.argv[1]
assert d in ("data", "data-small")
shutil.rmtree("%s/tables" % d)' $DATA || exit 1
fi

# the first reading: the pointer of stage 146 from scratch in all the schools, by one pass and by three
TRIAL=""
[ "$BLOCKS" != 0 ] && TRIAL="--blocks $BLOCKS"
export OMP_NUM_THREADS=1
first() {  # first NAME ROUNDS
  grep -q "TEACH150 teach done" $LOGS/teach151-$1.log 2>/dev/null && return 0
  python3 ../stage150/teach150.py --counts $COUNTS --like $B/data/heads/$CHOSEN.pt $FORM --plain $B/data/states/plain \
    --school $SCHOOLS --dev $V --probes $A/data/school-probes.jsonl --epochs $2 $TRIAL --head $DATA/heads/$1.pt \
    > $LOGS/teach151-$1.log 2>&1
}
if [ "${MX_TOGETHER:-0}" = 1 ]; then
  first whole-1 1 &
  first whole-3 3 &
  wait
else
  first whole-1 1
  first whole-3 3
fi
for name in whole-1 whole-3; do
  grep -q "TEACH150 teach done" $LOGS/teach151-$name.log || exit 1
done
python3 decide151.py --data $DATA --choose > $LOGS/choice.txt || exit 1
BEST=$(tail -n 1 $LOGS/choice.txt)
case "$BEST" in whole-1|whole-3) ;; *) echo "no first reading is chosen"; exit 1;; esac

# the first reading of the chosen pointer, kept once: the school of stage 145 and the first two new texts, then a
# piece of plain text (three blocks of ten) and the real questions
TWO=$(echo $NUMS | cut -d" " -f1-2)
collect() {  # collect TEXT STATES [--share S]
  local text=$1 states=$2
  shift 2
  grep -q "POINT148 collect " $LOGS/collect151-$text.log 2>/dev/null && [ -s $DATA/cache/$text.npz ] && return 0
  python3 $Q/point148.py collect --first $DATA/heads/$BEST.pt --counts $COUNTS --states $states \
    --out $DATA/cache/$text.npz "$@" > $LOGS/collect151-$text.log 2>&1
}
MS=$T
MC=$DATA/cache/squad-school.npz
collect squad-school $T --share $SHARE &
for n in $TWO; do
  collect school-$n $DATA/states/school-$n --share $SHARE &
  MS="$MS $DATA/states/school-$n"
  MC="$MC $DATA/cache/school-$n.npz"
done
wait
collect plain $B/data/states/plain --share 0.3 &
collect squad-valid $V &
wait
for text in squad-school plain squad-valid; do
  grep -q "POINT148 collect " $LOGS/collect151-$text.log || exit 1
done
for n in $TWO; do
  grep -q "POINT148 collect " $LOGS/collect151-school-$n.log || exit 1
done

# the second readers, one after the other (what is kept of the schools takes memory)
export OMP_NUM_THREADS=2
again() {  # again NAME --school STATES... --school-cache CACHES...
  local name=$1
  shift
  grep -q "POINT148 teach done" $LOGS/teach151-$name.log 2>/dev/null && return 0
  python3 $Q/point148.py teach --first $DATA/heads/$BEST.pt --counts $COUNTS --raw --out $DATA/heads/$name.pt \
    --plain $B/data/states/plain --plain-cache $DATA/cache/plain.npz --dev $V --dev-cache $DATA/cache/squad-valid.npz \
    --probes $A/data/school-probes.jsonl $TRIAL "$@" > $LOGS/teach151-$name.log 2>&1
}
again again-one --school $T --school-cache $DATA/cache/squad-school.npz
again again-more --school $MS --school-cache $MC
for name in again-one again-more; do
  grep -q "POINT148 teach done" $LOGS/teach151-$name.log || exit 1
done

# the readings: the real questions; the taught pages of the school of stage 145 (by the pointers of stages 146 and
# 148 too); the test of enwik8
export OMP_NUM_THREADS=1
read1() {  # read1 HEAD NAME STATES TEXT: a first reading alone
  grep -q "POINT146 .* reads " $LOGS/read151-$2-$4.log 2>/dev/null && [ -s $DATA/ll/$2.$4.npy ] && return 0
  python3 $C/point146.py read --counts $COUNTS --states $3 --head $1 --out $DATA/ll/$2.$4.npy \
    > $LOGS/read151-$2-$4.log 2>&1
}
read2() {  # read2 FIRST AGAIN NAME STATES TEXT: both readings
  grep -q "POINT148 .* reads " $LOGS/read151-$3-$5.log 2>/dev/null && [ -s $DATA/ll/$3.$5.npy ] && return 0
  python3 $Q/point148.py read --first $1 --again $2 --counts $COUNTS --states $4 --out $DATA/ll/$3.$5.npy \
    > $LOGS/read151-$3-$5.log 2>&1
}
H=$DATA/heads
read1 $H/whole-1.pt whole-1 $V squad-valid &
read1 $H/whole-3.pt whole-3 $V squad-valid &
read2 $H/$BEST.pt $H/again-one.pt again-one $V squad-valid &
read2 $H/$BEST.pt $H/again-more.pt again-more $V squad-valid &
wait
read1 $C/data/heads/seek-squad.pt seek-squad $T squad-school &
read1 $H/whole-1.pt whole-1 $T squad-school &
read1 $H/whole-3.pt whole-3 $T squad-school &
wait
read2 $C/data/heads/seek-squad.pt $Q/data/heads/again-squad.pt again-squad $T squad-school &
read2 $H/$BEST.pt $H/again-one.pt again-one $T squad-school &
read2 $H/$BEST.pt $H/again-more.pt again-more $T squad-school &
wait
read1 $H/$BEST.pt $BEST $P8 enwik8-test &
read2 $H/$BEST.pt $H/again-more.pt again-more $P8 enwik8-test &
wait
for pair in whole-1:squad-valid whole-3:squad-valid seek-squad:squad-school whole-1:squad-school \
            whole-3:squad-school $BEST:enwik8-test; do
  grep -q "POINT146 .* reads " $LOGS/read151-${pair%%:*}-${pair##*:}.log || exit 1
done
for pair in again-one:squad-valid again-more:squad-valid again-squad:squad-school again-one:squad-school \
            again-more:squad-school again-more:enwik8-test; do
  grep -q "POINT148 .* reads " $LOGS/read151-${pair%%:*}-${pair##*:}.log || exit 1
done
if [ "${MX_ONLY_DEV:-0}" = 1 ]; then
  python3 decide151.py --data $DATA --part dev --rules | tee $LOGS/decision-dev.txt
  exit ${PIPESTATUS[0]}
fi
python3 decide151.py --data $DATA --part dev > $LOGS/decision-dev.txt || exit 1
python3 decide151.py --data $DATA | tee $LOGS/decision.txt
exit ${PIPESTATUS[0]}
