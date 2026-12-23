#!/bin/bash
# Stage 147 (named in README before the run): a ladder of readers under one pointer.  Four cells of one make taught
# by one recipe (stages 123 and 125: 11 epochs with the foreign memory of 900 MB) -- dm-64 (0.25 M weights), dm-128
# (0.52 M), dm-256 (1.36 M) and a second seed of dm-256 -- read the school of real questions of stage 145 once
# (stage144/states144.py, unchanged), a pointer of the form of stage 146 is taught on the states of each
# (stage146/point146.py, unchanged; the school of real questions only, as seek-squad), and reads the real questions.
# The fifth rung is the cell of the main line (dm-256, 33 epochs): the pointer seek-squad of stage 146.  The rules
# are applied by decide147.py.
# Needs stage 146 done, the school text of stage 145 with its memory and tables, the memory of enwik8 and its
# foreign tables.  MX_ENWIK8: enwik8.
E8=${MX_ENWIK8:?the path of enwik8}
cd "$(dirname "$0")" || exit 1
mkdir -p logs data/states data/heads data/ll
A=../stage145
B=../stage144
P=../stage146
MEM=../stage114/data/cache-standard
LIB=../stage123/data/cache-foreign
FORM="--search --start 3 --prefix --relative"
CELLS="dm-64:../stage125/data/models/enwik8__dev-dm-64-e11-foreign.keep
dm-128:../stage125/data/models/enwik8__dev-dm-128-e11-foreign.keep
dm-256:../stage123/data/models/enwik8__dev-dm-256-e11-foreign.keep
dm-256-seed1:../stage123/data/models/enwik8__dev-dm-256-e11-foreign-seed1.keep"
[ -s $B/logs/choice.txt ] || { echo "stage 144 has not chosen a pointer"; exit 1; }
CHOSEN=$(tail -n 1 $B/logs/choice.txt)
[ -s $B/data/heads/$CHOSEN.pt ] || { echo "the pointer $CHOSEN of stage 144 is not there"; exit 1; }
grep -q "^  A: " $P/logs/decision.txt 2>/dev/null || { echo "stage 146 is not done"; exit 1; }
[ -s $P/data/word-counts.npz ] || { echo "the word counts of stage 146 are not there"; exit 1; }
[ -e $A/data/tables/done ] && [ -d $A/data/cache-school ] || { echo "the memory or the tables of the school text are not there"; exit 1; }
for pair in $CELLS; do
  [ -s ${pair#*:} ] || { echo "the cell ${pair#*:} is not there"; exit 1; }
done

# every cell reads the school, its dev and test halves and a piece of plain text once
export OMP_NUM_THREADS=4
for pair in $CELLS; do
  name=${pair%%:*}
  keep=${pair#*:}
  python3 $B/states144.py --keep $keep --out data/states/$name-squad-school --text $A/data/school8 \
    --cache $A/data/cache-school --foreign $A/data/tables/size-08115 --split test >> logs/states147.log 2>&1 || exit 1
  python3 $B/states144.py --keep $keep --out data/states/$name-squad-valid --text $A/data/school8 \
    --cache $A/data/cache-school --foreign $A/data/tables/size-08115 --split valid >> logs/states147.log 2>&1 || exit 1
  python3 $B/states144.py --keep $keep --out data/states/$name-plain --text "$E8" --cache $MEM --foreign $LIB \
    --piece 24 --size 8 >> logs/states147.log 2>&1 || exit 1
done

# four pointers taught at once, a thread each
export OMP_NUM_THREADS=1
for pair in $CELLS; do
  name=${pair%%:*}
  grep -q "POINT146 teach done" logs/teach147-$name.log 2>/dev/null && continue
  python3 $P/point146.py teach --counts $P/data/word-counts.npz --like $B/data/heads/$CHOSEN.pt $FORM \
    --plain data/states/$name-plain --head data/heads/$name.pt --school data/states/$name-squad-school \
    --dev data/states/$name-squad-valid --probes $A/data/school-probes.jsonl > logs/teach147-$name.log 2>&1 &
done
wait
for pair in $CELLS; do
  grep -q "POINT146 teach done" logs/teach147-${pair%%:*}.log || exit 1
done

for pair in $CELLS; do
  name=${pair%%:*}
  grep -q "POINT146 .* reads " logs/read147-$name.log 2>/dev/null && continue
  python3 $P/point146.py read --counts $P/data/word-counts.npz --states data/states/$name-squad-valid \
    --head data/heads/$name.pt --out data/ll/$name.squad-valid.npy > logs/read147-$name.log 2>&1 &
done
wait
for pair in $CELLS; do
  grep -q "POINT146 .* reads " logs/read147-${pair%%:*}.log || exit 1
done
python3 decide147.py --part dev > logs/decision-dev.txt || exit 1
python3 decide147.py | tee logs/decision.txt
