#!/bin/bash
# Stage 146 (named in README before the run): a pointer that searches the page.  Two pointers of the form stage 144
# chose, to which point146.py adds the search of the page (with beginnings of words and relative strength) and three
# words of the start of the line -- the form that did best in the trial on the dev half -- are taught from scratch on
# the states the cell kept in stages 144 and 145: seek-squad -- in the school of real questions, seek-both -- in it
# and in the school of stage 142.  They read the real questions, the plain answers of
# stage 139 and the test of enwik8 (point146.py read); the rules are applied next to their twins of stage 145, which
# do not search (decide146.py).
# Needs stages 144 and 145 done: their kept states, pointers and logs.  MX_ENWIK8: enwik8 (for the word counts).
E8=${MX_ENWIK8:?the path of enwik8}
cd "$(dirname "$0")" || exit 1
mkdir -p logs data/heads data/ll
A=../stage145
B=../stage144
FORM="--search --start 3 --prefix --relative"
[ -s $B/logs/choice.txt ] || { echo "stage 144 has not chosen a pointer"; exit 1; }
CHOSEN=$(tail -n 1 $B/logs/choice.txt)
[ -s $B/data/heads/$CHOSEN.pt ] || { echo "the pointer $CHOSEN of stage 144 is not there"; exit 1; }
for s in school dev plain facts-test facts-valid enwik8-test; do
  [ -e $B/data/states/$s/done ] || { echo "the kept states $s of stage 144 are not there"; exit 1; }
done
for s in squad-school squad-valid; do
  [ -e $A/data/states/$s/done ] || { echo "the kept states $s of stage 145 are not there"; exit 1; }
done
grep -q "^  A: " $A/logs/decision.txt 2>/dev/null || { echo "stage 145 is not done"; exit 1; }

[ -s data/word-counts.npz ] || python3 point146.py counts --enwik8 "$E8" --out data/word-counts.npz \
  > logs/counts146.log 2>&1 || exit 1

# two pointers taught at once, two threads each
export OMP_NUM_THREADS=2
teach() {  # teach NAME ARGS...
  local name=$1
  shift
  grep -q "POINT146 teach done" logs/teach146-$name.log 2>/dev/null && return 0
  python3 point146.py teach --counts data/word-counts.npz --like $B/data/heads/$CHOSEN.pt $FORM \
    --plain $B/data/states/plain --head data/heads/$name.pt "$@" > logs/teach146-$name.log 2>&1
}
teach seek-squad --school $A/data/states/squad-school --dev $A/data/states/squad-valid \
  --probes $A/data/school-probes.jsonl &
teach seek-both --school $A/data/states/squad-school $B/data/states/school --dev $A/data/states/squad-valid \
  $B/data/states/dev --probes $A/data/school-probes.jsonl ../stage142/data/school-probes.jsonl &
wait
for name in seek-squad seek-both; do
  grep -q "POINT146 teach done" logs/teach146-$name.log || exit 1
done

# the readings, four at a time
export OMP_NUM_THREADS=1
reading() {  # reading NAME STATES TEXT
  grep -q "POINT146 .* reads " logs/read146-$1-$3.log 2>/dev/null && return 0
  python3 point146.py read --counts data/word-counts.npz --states $2 --head data/heads/$1.pt --out data/ll/$1.$3.npy \
    > logs/read146-$1-$3.log 2>&1
}
for name in seek-squad seek-both; do
  reading $name $A/data/states/squad-valid squad-valid &
  reading $name $B/data/states/facts-valid facts-valid &
done
wait
for name in seek-squad seek-both; do
  reading $name $B/data/states/facts-test facts-test &
  reading $name $B/data/states/enwik8-test enwik8-test &
done
wait
for text in squad-valid facts-valid facts-test enwik8-test; do
  for name in seek-squad seek-both; do
    grep -q "POINT146 .* reads " logs/read146-$name-$text.log || exit 1
  done
done
python3 decide146.py --part dev > logs/decision-dev.txt || exit 1
python3 decide146.py | tee logs/decision.txt
