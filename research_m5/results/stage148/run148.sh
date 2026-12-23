#!/bin/bash
# Stage 148 (named in README before the run): the pointer reads the found place again.  On top of the two pointers of
# stage 146 (seek-squad, seek-both; frozen) a small reader is taught that reads again the run of 48 words of the page
# on which the first reading put the most weight (point148.py): again-squad on top of seek-squad in the school of
# real questions, again-both on top of seek-both in it and in the school of stage 142.  The first readings are kept
# once (collect), the second readers are taught on them, then both readings read the real questions, the plain
# answers of stage 139 and the test of enwik8 (read); the rules are applied next to the first readings alone
# (decide148.py).
# Needs stages 144, 145 and 146 done: their kept states, pointers, word counts and logs.  A step that is done is not
# done again.
cd "$(dirname "$0")" || exit 1
mkdir -p logs data/cache data/heads data/ll
A=../stage145
B=../stage144
C=../stage146
FORM="--raw"
COUNTS=$C/data/word-counts.npz
for s in school dev plain facts-test facts-valid enwik8-test; do
  [ -e $B/data/states/$s/done ] || { echo "the kept states $s of stage 144 are not there"; exit 1; }
done
for s in squad-school squad-valid; do
  [ -e $A/data/states/$s/done ] || { echo "the kept states $s of stage 145 are not there"; exit 1; }
done
grep -q "^  A: " $C/logs/decision.txt 2>/dev/null || { echo "stage 146 is not done"; exit 1; }
for name in seek-squad seek-both; do
  [ -s $C/data/heads/$name.pt ] || { echo "the pointer $name of stage 146 is not there"; exit 1; }
done
[ -s $COUNTS ] || { echo "the word counts of stage 146 are not there"; exit 1; }

# the first readings, kept once: three at a time, the largest (the school of stage 142, a half of its blocks) apart --
# for the memory; of plain text three blocks of ten
export OMP_NUM_THREADS=1
collect() {  # collect NAME STATES TEXT [--share S]: the first reading of a text by seek-NAME
  local name=$1 states=$2 text=$3
  shift 3
  grep -q "POINT148 collect " logs/collect148-$name-$text.log 2>/dev/null && [ -s data/cache/$name.$text.npz ] && return 0
  python3 point148.py collect --first $C/data/heads/seek-$name.pt --counts $COUNTS --states $states \
    --out data/cache/$name.$text.npz "$@" > logs/collect148-$name-$text.log 2>&1
}
for name in squad both; do
  collect $name $A/data/states/squad-school squad-school &
  collect $name $B/data/states/plain plain --share 0.3 &
  collect $name $A/data/states/squad-valid squad-valid &
  wait
done
collect both $B/data/states/school school --share 0.5 &
collect both $B/data/states/dev dev &
wait
for pair in squad:squad-school squad:plain squad:squad-valid both:squad-school both:school both:dev both:plain \
            both:squad-valid; do
  grep -q "POINT148 collect " logs/collect148-${pair%%:*}-${pair##*:}.log || exit 1
done

# the two second readers are taught one after the other (what was kept of two schools takes memory)
export OMP_NUM_THREADS=2
teach() {  # teach NAME FIRST ARGS...
  local name=$1 first=$2
  shift 2
  grep -q "POINT148 teach done" logs/teach148-$name.log 2>/dev/null && return 0
  python3 point148.py teach --first $C/data/heads/$first.pt --counts $COUNTS $FORM --out data/heads/$name.pt "$@" \
    > logs/teach148-$name.log 2>&1
}
teach again-squad seek-squad --school $A/data/states/squad-school --school-cache data/cache/squad.squad-school.npz \
  --plain $B/data/states/plain --plain-cache data/cache/squad.plain.npz \
  --dev $A/data/states/squad-valid --dev-cache data/cache/squad.squad-valid.npz --probes $A/data/school-probes.jsonl
teach again-both seek-both --school $A/data/states/squad-school $B/data/states/school \
  --school-cache data/cache/both.squad-school.npz data/cache/both.school.npz \
  --plain $B/data/states/plain --plain-cache data/cache/both.plain.npz \
  --dev $A/data/states/squad-valid $B/data/states/dev --dev-cache data/cache/both.squad-valid.npz data/cache/both.dev.npz \
  --probes $A/data/school-probes.jsonl ../stage142/data/school-probes.jsonl
for name in again-squad again-both; do
  grep -q "POINT148 teach done" logs/teach148-$name.log || exit 1
done

# the readings by both readings together, four at a time
export OMP_NUM_THREADS=1
reading() {  # reading NAME FIRST STATES TEXT
  grep -q "POINT148 .* reads " logs/read148-$1-$4.log 2>/dev/null && return 0
  python3 point148.py read --first $C/data/heads/$2.pt --again data/heads/$1.pt --counts $COUNTS --states $3 \
    --out data/ll/$1.$4.npy > logs/read148-$1-$4.log 2>&1
}
for pair in again-squad:seek-squad again-both:seek-both; do
  reading ${pair%%:*} ${pair##*:} $A/data/states/squad-valid squad-valid &
  reading ${pair%%:*} ${pair##*:} $B/data/states/facts-valid facts-valid &
done
wait
for pair in again-squad:seek-squad again-both:seek-both; do
  reading ${pair%%:*} ${pair##*:} $B/data/states/facts-test facts-test &
  reading ${pair%%:*} ${pair##*:} $B/data/states/enwik8-test enwik8-test &
done
wait
for text in squad-valid facts-valid facts-test enwik8-test; do
  for name in again-squad again-both; do
    grep -q "POINT148 .* reads " logs/read148-$name-$text.log || exit 1
  done
done
python3 decide148.py --part dev > logs/decision-dev.txt || exit 1
python3 decide148.py | tee logs/decision.txt
