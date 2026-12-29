#!/bin/bash
# Stage 227: the reference and the same 256 examples.  Stage 224: the device with no net takes a new kind of
# questions from the first 256 answers of its school.  The reference of the line -- GPT-2 small of stage 165 (the
# kept weights; all of them taught on the questions of SQuAD) -- gets the same examples here: the first 256
# questions of each of the four schools (NaturalQuestionsShort, HotpotQA, NewsQA, RelationExtraction), 1024 pages,
# taught as it was taught in stage 165 (equal227.py teach: the same aim, rate and batches, three epochs, the weights
# after the last epoch).  One model holds the four kinds.  Before that school it writes its answers to the questions
# of NewsQA (it has not read them yet); after it -- to the questions stage 218 asked (gen176.py of stage 176, as it
# is).  equal227.py decide reads the rule of README next to the device of stage 224.  The steps can be repeated.
#
#   MX_ENWIK8          the path of enwik8
#   MX_TRAIN           the folder with the training sets of MRQA (NAME.jsonl.gz)
#   MX_SETS            the folder with the development sets of MRQA
#   MX_GPTPY, MX_GPT   a python with transformers and the folder that holds gpt2
#   MX_SMALL=1         a trial: the texts are made as in the run and stay for it; the school is the first 8 pages
#                      of every text, one epoch; the first MX_FIRST (12) answers of the dev part of every text are
#                      written, in data-small and logs-small; no rule
#   MX_THREADS         the threads of a step (4)
E8=${MX_ENWIK8:?the path of enwik8}
TRAIN=${MX_TRAIN:?the folder with the training sets of MRQA}
SETS=${MX_SETS:?the folder with the development sets of MRQA}
GPTPY=${MX_GPTPY:?a python with transformers}
GPT=${MX_GPT:?the folder that holds gpt2}
cd "$(dirname "$0")" || exit 1
R=${MX_RESULTS:-..}
OTHER=$R/stage188/data
FULL=$R/stage218/data     # the questions, the places of the answers; the answers of the files of the whole schools
SMALLER=$R/stage224/data  # the answers of the files of 256 examples
LAW=$R/stage222/law.json
START=$R/stage165/data/gpt165.pt
BEFORE="$R/stage176/data/gpt176.alone.jsonl $OTHER/gpt176.o1.jsonl $OTHER/gpt176.o2.jsonl"
CELL=$R/stage225/data/answers  # the device over the cell of words, if stage 225 has run: for reading
TH=${MX_THREADS:-4}
BASE=data   # the texts: the trial and the run both stand on them
BLOGS=logs
if [ "${MX_SMALL:-0}" = 1 ]; then
  DATA=data-small; LOGS=logs-small; PART="--part dev --first ${MX_FIRST:-12}"; TEACH="--take 8 --epochs 1 --small"
else
  DATA=data; LOGS=logs; PART="--part test"; TEACH="--take 256"
fi
# the texts, as they are named in README (more8-1, more8-2, more8-3 of stage 199; re8 and other8-3 of stage 218)
WANT="more8-1 7d17996d31d63cec13e412c9e638a74a440b1dc4d031a21d7a4795a8f28447bc
more8-2 ee0cdcee59d6f87fcb3cd11a442d0ce201294ef3b35749d37f2697ab6879c154
more8-3 1a2bbc666a413d1d72c58bedbf542da573ce2388418f98539d26d32513ca4478
re8 ed363a4dced1bcb23f4de2c914fb68974f4fa45fb0eb0e91e8aaa5a5e08375a3
other8-3 dd62e8d2c6658bb8b03ed166353ce424c802ced1602ae12cd7df5fd8f9b14770"
for f in "$E8" "$START" "$GPT/gpt2/config.json" "$R/stage162/data/alone8" "$R/stage162/data/alone-probes.jsonl" \
         "$OTHER/other8-1" "$OTHER/other8-2" "$OTHER/other-probes-1.jsonl" "$OTHER/other-probes-2.jsonl" \
         "$OTHER/gold.json" "$R/stage175/data/gold.json" "$R/stage199/text199.py" "$R/stage218/text218.py" \
         "$R/stage176/gen176.py" "$R/stage224/few224.py" "$FULL/questions.npz" "$FULL/gold-3.json" \
         "$SMALLER/pages.npz" "$LAW" "$FULL/more-probes-1.jsonl" "$FULL/more-probes-2.jsonl" \
         "$FULL/more-probes-3.jsonl" "$FULL/re-probes.jsonl" "$FULL/other-probes-3.jsonl" $BEFORE; do
  [ -s "$f" ] || { echo "$f is not there"; exit 1; }
done
for w in words nq hotpot news re; do
  for t in alone o1 o2 o3; do
    for f in "$FULL/answers/$w.$t.jsonl" "$SMALLER/answers/$w.$t.jsonl"; do
      [ -s "$f" ] || { echo "$f is not there"; exit 1; }
    done
  done
done
mkdir -p $BASE $BLOGS $DATA/before $DATA/after $LOGS || exit 1
export PYTHONDONTWRITEBYTECODE=1 MX_RESULTS=$R
say() { echo "$(date -u +%H:%M:%S) $*"; }
gone() {  # gone PATH: a folder or a file of the data of this stage is removed
  python3 -c 'import os, shutil, sys
path = os.path.abspath(sys.argv[1])
assert "/stage227/data" in path and path.count("/stage227/") == 1, path
if os.path.isdir(path):
    shutil.rmtree(path)
elif os.path.exists(path):
    os.remove(path)' "$1"
}

# 1. the texts: the three school texts of stage 199, the school of RelationExtraction, the test of NewsQA
texts_there() {
  local k
  grep -q "TEXT199 done" $BLOGS/text199.log 2>/dev/null && grep -q "TEXT218 done" $BLOGS/text218.log 2>/dev/null \
    || return 1
  for k in 1 2 3; do [ -s $BASE/more8-$k ] && [ -s $BASE/more-probes-$k.jsonl ] || return 1; done
  [ -s $BASE/re8 ] && [ -s $BASE/re-probes.jsonl ] && [ -s $BASE/other8-3 ] && [ -s $BASE/other-probes-3.jsonl ] \
    && [ -s $BASE/gold-3.json ]
}
if ! texts_there; then
  OMP_NUM_THREADS=1 python3 -I $R/stage199/text199.py --train "$TRAIN" --dev "$SETS" --enwik8 "$E8" --out $BASE \
    > $BLOGS/text199.log 2>&1
  grep -q "TEXT199 done" $BLOGS/text199.log || { echo "text199.py failed: $BLOGS/text199.log"; exit 1; }
  OMP_NUM_THREADS=1 python3 -I $R/stage218/text218.py --sets "$SETS" --enwik8 "$E8" \
    --taken $OTHER/other-probes-1.jsonl $OTHER/other-probes-2.jsonl --tests $OTHER/other8-1 $OTHER/other8-2 \
    --school $BASE/more8-3 --out $BASE > $BLOGS/text218.log 2>&1
  texts_there || { echo "text218.py failed: $BLOGS/text218.log"; exit 1; }
fi
if ! [ -e $BASE/texts-checked ]; then  # the texts named in README, byte for byte; the answers stand as in stage 218
  echo "$WANT" | while read -r name want; do
    [ "$(sha256sum $BASE/$name | cut -d" " -f1)" = "$want" ] || { echo "$name is not the text named in README"; exit 1; }
  done || exit 1
  for name in more-probes-1.jsonl more-probes-2.jsonl more-probes-3.jsonl re-probes.jsonl other-probes-3.jsonl \
              gold-3.json; do
    cmp -s $BASE/$name $FULL/$name || { echo "$name is not the file of stage 218"; exit 1; }
  done
  touch $BASE/texts-checked
  say "the five texts are the texts named in README; the answers stand where they stood in stage 218"
fi

writes() {  # writes LOG WEIGHTS OUT NAME TEXT PROBES [NAME TEXT PROBES ...]: the reference writes its answers
  local log=$1 weights=$2 out=$3 reads="" n
  shift 3
  while [ $# -ge 3 ]; do
    reads="$reads --read $1 $2 $3"
    shift 3
  done
  grep -q "GEN176 done" $log 2>/dev/null || OMP_NUM_THREADS=$TH "$GPTPY" -I $R/stage176/gen176.py --model "$GPT/gpt2" \
    --weights $weights --out $out $PART $reads --device cpu > $log 2>&1
  grep -q "GEN176 done" $log || { echo "gen176.py failed: $log"; tail -n 3 $log; return 1; }
  grep "answers written" $log | sed 's/: [^ ]*gpt176[^ ]*jsonl//' | cut -c1-160 | while read -r n; do say "$n"; done
}

# 2. before the school: the reference writes its answers to the questions of NewsQA
writes $LOGS/gen-before.log $START $DATA/before o3 $BASE/other8-3 $BASE/other-probes-3.jsonl || exit 1
[ -s $DATA/before/gpt176.o3.jsonl ] || { echo "no answers to NewsQA before the school"; exit 1; }

# 3. the school: the first pages of the four school texts
if ! grep -q "EQUAL227 teach done" $LOGS/teach.log 2>/dev/null || ! [ -s $DATA/gpt227.pt ]; then
  OMP_NUM_THREADS=$TH "$GPTPY" -I equal227.py teach --model "$GPT/gpt2" --start $START \
    --school $BASE/more8-1 $BASE/more8-2 $BASE/more8-3 $BASE/re8 $TEACH --save $DATA/gpt227.pt --device cpu \
    > $LOGS/teach.log 2>&1
  grep -q "EQUAL227 teach done" $LOGS/teach.log && [ -s $DATA/gpt227.pt ] \
    || { echo "equal227.py teach failed: $LOGS/teach.log"; tail -n 3 $LOGS/teach.log; exit 1; }
fi
say "$(grep "EQUAL227 teach on" $LOGS/teach.log | sed 's/.*EQUAL227 teach on/taught on/' | cut -c1-330)"
grep "^epoch \|EQUAL227 teach done" $LOGS/teach.log | cut -c1-160 | while read -r line; do say "$line"; done

# 4. after the school: the answers to the questions stage 218 asked
writes $LOGS/gen-after.log $DATA/gpt227.pt $DATA/after alone $R/stage162/data/alone8 \
  $R/stage162/data/alone-probes.jsonl o1 $OTHER/other8-1 $OTHER/other-probes-1.jsonl o2 $OTHER/other8-2 \
  $OTHER/other-probes-2.jsonl o3 $BASE/other8-3 $BASE/other-probes-3.jsonl || exit 1

# 5. the rule
decide() {  # decide PART OUT [--trial]
  python3 -I -B equal227.py decide --questions $FULL/questions.npz --pages $SMALLER/pages.npz --law $LAW --part $1 \
    --few $SMALLER/answers --all $FULL/answers --gold-news $FULL/gold-3.json --before $BEFORE \
    $DATA/before/gpt176.o3.jsonl --after $DATA/after --cell $CELL $3 > $LOGS/$2.txt 2> $LOGS/$2.err \
    || { echo "equal227.py decide failed: $LOGS/$2.err"; cat $LOGS/$2.txt; tail -n 5 $LOGS/$2.err; return 1; }
  cat $LOGS/$2.txt
}
if [ "${MX_SMALL:-0}" = 1 ]; then
  decide dev dev --trial || exit 1
  gone $DATA/gpt227.pt || exit 1  # the weights of the trial: half a GB
  say "run227 small done: 8 pages of every school, one epoch, the first answers of the dev parts"
  exit 0
fi
decide test decision || exit 1
# the run ended well: the texts are removed (they are made again in minutes); the taught weights stay
for name in more8-1 more8-2 more8-3 re8 other8-3; do
  gone $BASE/$name || exit 1
done
say "run227 done"
