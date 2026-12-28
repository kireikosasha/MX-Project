#!/bin/bash
# stage 201 (named in README): is the kind of thing a question asks for in the vectors of words counted from the
# library?  Vectors are counted from the first 90 MB and 900 MB of enwik9 with no teaching; a small judge reads a
# question alone and says the kind of the answer (a number, a name, a common word); it is taught on the questions of
# the school of SQuAD and asked the questions of the five sets of stage 188.  It knows the words of the school only,
# or also the counted vectors, or also the vectors given from outside (GloVe of trial154, if the file is there).
#   MX_SMALL=1: a trial -- vectors of the first 10 MB, the first 5000 questions of the school, one epoch, one seed,
#   the dev part only, no rule.
#   MX_ENWIK9, MX_SQUAD: enwik9 and the folder of train-v1.1.json.
cd "$(dirname "$0")" || exit 1
R=..
say() { echo "$(date -u +%H:%M:%S) $*"; }
ENWIK9=${MX_ENWIK9:?the path of enwik9}
SCHOOL=${MX_SQUAD:?the folder of SQuAD}/train-v1.1.json
OTHER=$R/stage188/data
GIVEN=$R/trial154/data/glove100.npz
for f in "$ENWIK9" "$SCHOOL" $OTHER/other8-1 $OTHER/other8-2 $OTHER/other-probes-1.jsonl \
    $OTHER/other-probes-2.jsonl $OTHER/gold.json $OTHER/answers/blind.o1.jsonl $OTHER/answers/blind.o2.jsonl \
    $OTHER/gpt176.o1.jsonl $OTHER/gpt176.o2.jsonl; do
  [ -s "$f" ] || { echo "$f is not there"; exit 1; }
done
if [ "${MX_SMALL:-0}" = 1 ]; then
  DATA=data-small; LOGS=logs-small; SIZES="10"; CHUNK=10; FEW="--some 5000 --epochs 1 --seeds 1"; PARTS="dev"
  TRIAL="--trial"
else
  DATA=data; LOGS=logs; SIZES="90 900"; CHUNK=90; FEW=""; PARTS="dev test"; TRIAL=""
fi
mkdir -p $DATA/vectors $DATA/judges $LOGS

# 1. the vectors are counted
need=""
for size in $SIZES; do
  [ -s $DATA/vectors/counted-$(printf %05d $size).npz ] || need=1
done
if [ -n "$need" ]; then
  OMP_NUM_THREADS=4 python3 kind201.py vectors --text "$ENWIK9" --sizes $SIZES --chunk $CHUNK --out $DATA/vectors \
    > $LOGS/vectors.log 2>&1 \
    || { echo "kind201.py vectors failed: $LOGS/vectors.log"; tail -n 5 $LOGS/vectors.log; exit 1; }
fi
grep "KIND201 vectors" $LOGS/vectors.log | cut -c1-300

# 2. the judges
judge() {  # judge NAME [VECTORS]
  local name=$1 out=$DATA/judges/$1.json log=$LOGS/judge-$1.log with=""
  grep -q "KIND201 judge $name done" $log 2>/dev/null && [ -s $out ] && return 0
  [ -n "$2" ] && with="--vectors $2"
  OMP_NUM_THREADS=4 python3 kind201.py judge --name $name $with --school "$SCHOOL" \
    --text $OTHER/other8-1 $OTHER/other8-2 --probes $OTHER/other-probes-1.jsonl $OTHER/other-probes-2.jsonl \
    --gold $OTHER/gold.json --parts $PARTS $FEW --out $out > $log 2>&1
  grep -q "KIND201 judge $name done" $log && [ -s $out ] \
    || { echo "kind201.py judge failed: $log"; tail -n 5 $log; return 1; }
  grep "KIND201 judge $name" $log | cut -c1-330
}
judge school || exit 1
for size in $SIZES; do
  judge counted-$(printf %05d $size) $DATA/vectors/counted-$(printf %05d $size).npz || exit 1
done
if [ -s $GIVEN ]; then
  judge given $GIVEN || exit 1
else
  say "the vectors given from outside are not there ($GIVEN): the rule G is not read"
fi

# 3. the decision
python3 decide201.py --results $DATA/judges --device "$OTHER/answers/blind.{}.jsonl" \
  --reference "$OTHER/gpt176.{}.jsonl" --gold $OTHER/gold.json $TRIAL > $LOGS/decision.txt 2> $LOGS/decision.err \
  || { echo "decide201.py failed: $LOGS/decision.err"; cat $LOGS/decision.err; exit 1; }
cat $LOGS/decision.txt
if [ "${MX_SMALL:-0}" = 1 ]; then
  say "run201 small done"
else
  say "run201 done"
fi
