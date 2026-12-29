#!/bin/bash
# Stage 225: the whole device over the cell of words.  Stage 216: a cell of words taught on 356 MB of text (cell.pt
# of the rung 256:356:1) reads the page beside the counted dictionary, and the reader over it (reader.pt, taught on
# the questions of SQuAD) is the reader of the device.  Here that reader is taught further on the questions of ONE
# other set, as words was in stages 218 and 224 (tune210.py of stage 210 as it is): NaturalQuestionsShort, HotpotQA,
# NewsQA (the school texts of stage 199) and RelationExtraction (re8 of text218.py) -- twice a set: on the whole
# school (the files nq, hotpot, news, re) and on its first 256 answers (--take 256: the files nq-few, ...).  The nine
# readers answer the questions of SQuAD alone under their pages, the two texts of stage 188 and the questions of
# the development file of NewsQA (other8-3); whole225.py gives every question to one file by the routes of stages
# 222 and 224 (they do not look at a reader) and reads the rules of README next to the device with no net.  The
# steps can be repeated.
#
#   MX_ENWIK8    the path of enwik8
#   MX_SQUAD     the folder with train-v1.1.json and dev-v1.1.json
#   MX_TRAIN     the folder with the training sets of MRQA (NAME.jsonl.gz)
#   MX_SETS      the folder with the development sets of MRQA
#   MX_SMALL=1   a trial: the texts are made as in the run and stay for it; the first 400 000 bytes of every text
#                are read, every file is taught one short epoch, the dev parts only are answered, in data-small and
#                logs-small; no rule
#   MX_BYTES     how many bytes of every text the trial reads (400000)
#   MX_THREADS   the threads of a step (4)
#   MX_DISK      MB of free disk asked for before the states are made (7000; 4500 for a pair of schools)
E8=${MX_ENWIK8:?the path of enwik8}
SQUAD=${MX_SQUAD:?the folder with the files of SQuAD}
TRAIN=${MX_TRAIN:?the folder with the training sets of MRQA}
SETS=${MX_SETS:?the folder with the development sets of MRQA}
cd "$(dirname "$0")" || exit 1
R=${MX_RESULTS:-..}
COUNTS=$R/stage146/data/word-counts.npz
VECTORS=$R/stage201/data/vectors/counted-00900.npz
RUNG=$R/stage216/data/work/rungs/256-356-1   # the cell of stage 216, its reader and the answers of that reader
CELL=$RUNG/cell.pt
READER=$RUNG/reader.pt
GOLD=$R/stage175/data/gold.json
OTHER=$R/stage188/data
FULL=$R/stage218/data   # the questions, the places of the answers; the answers of the files with no net (schools)
SMALLER=$R/stage224/data  # the pages of the questions; the answers of the files with no net (256 examples)
LAW=$R/stage222/law.json
GPT="$R/stage176/data/gpt176.alone.jsonl $R/stage188/data/gpt176.o1.jsonl $R/stage188/data/gpt176.o2.jsonl"
FEW=256
TH=${MX_THREADS:-4}
BASE=data   # the texts: the trial and the run both stand on them
BLOGS=logs
if [ "${MX_SMALL:-0}" = 1 ]; then
  DATA=data-small; LOGS=logs-small; PART="--part dev"; TRIAL="--trial"; BYTES=${MX_BYTES:-400000}
  STEPS_ALL="--steps 2 --epochs 1"; STEPS_FEW="--take $FEW --steps 2 --epochs 1"
else
  DATA=data; LOGS=logs; PART=""; TRIAL=""; BYTES=0; STEPS_ALL=""; STEPS_FEW="--take $FEW"
fi
KINDS="nq hotpot news re"
FILES="nq hotpot news re nq-few hotpot-few news-few re-few"
# the texts, as they are named in README (more8-1, more8-2, more8-3 of stage 199; re8 and other8-3 of stage 218)
WANT="more8-1 7d17996d31d63cec13e412c9e638a74a440b1dc4d031a21d7a4795a8f28447bc
more8-2 ee0cdcee59d6f87fcb3cd11a442d0ce201294ef3b35749d37f2697ab6879c154
more8-3 1a2bbc666a413d1d72c58bedbf542da573ce2388418f98539d26d32513ca4478
re8 ed363a4dced1bcb23f4de2c914fb68974f4fa45fb0eb0e91e8aaa5a5e08375a3
other8-3 dd62e8d2c6658bb8b03ed166353ce424c802ced1602ae12cd7df5fd8f9b14770"
for f in "$E8" "$SQUAD/train-v1.1.json" "$SQUAD/dev-v1.1.json" "$COUNTS" "$VECTORS" "$CELL" "$READER" "$GOLD" "$LAW" \
         "$RUNG/answers/reader.alone.jsonl" "$RUNG/answers/reader.o1.jsonl" "$RUNG/answers/reader.o2.jsonl" \
         "$R/stage162/data/alone8" "$R/stage162/data/alone-probes.jsonl" "$OTHER/other8-1" "$OTHER/other8-2" \
         "$OTHER/other-probes-1.jsonl" "$OTHER/other-probes-2.jsonl" "$OTHER/gold.json" \
         "$R/stage186/logs/check-agree.log" "$R/stage199/text199.py" "$R/stage218/text218.py" \
         "$R/stage210/tune210.py" "$R/stage216/cell216.py" "$R/stage222/page222.py" "$R/stage224/few224.py" \
         "$FULL/questions.npz" "$FULL/gold-3.json" "$SMALLER/pages.npz" \
         "$FULL/more-probes-1.jsonl" "$FULL/more-probes-2.jsonl" "$FULL/more-probes-3.jsonl" "$FULL/re-probes.jsonl" \
         "$FULL/other-probes-3.jsonl" $GPT; do
  [ -s "$f" ] || { echo "$f is not there"; exit 1; }
done
for w in words nq hotpot news re; do
  for t in alone o1 o2 o3; do
    for f in "$FULL/answers/$w.$t.jsonl" "$SMALLER/answers/$w.$t.jsonl"; do
      [ -s "$f" ] || { echo "$f is not there"; exit 1; }
    done
  done
done
grep -q "FREE186 agree: the same answer at" $R/stage186/logs/check-agree.log \
  || { echo "the check of the collect without pointers (stage 186) has not passed"; exit 1; }
mkdir -p $BASE $BLOGS $DATA/states $DATA/cache $DATA/heads $DATA/answers $DATA/probes $LOGS || exit 1
export PYTHONDONTWRITEBYTECODE=1
say() { echo "$(date -u +%H:%M:%S) $*"; }
disk_mb() { df --output=avail -BM . | tail -1 | tr -dc 0-9; }
gone() {  # gone PATH: a folder or a file of the data of this stage is removed
  python3 -c 'import os, shutil, sys
path = os.path.abspath(sys.argv[1])
assert "/stage225/data" in path and path.count("/stage225/") == 1, path
if os.path.isdir(path):
    shutil.rmtree(path)
elif os.path.exists(path):
    os.remove(path)' "$1"
}
text_of() {  # text_of NAME: the text
  case "$1" in
    alone) echo "$R/stage162/data/alone8";;
    o1) echo "$OTHER/other8-1";;
    o2) echo "$OTHER/other8-2";;
    o3) echo "$BASE/other8-3";;
    re) echo "$BASE/re8";;
    *) echo "$BASE/more8-${1#more-}";;
  esac
}
all_probes_of() {  # all_probes_of NAME: where the answers stand in the whole text
  case "$1" in
    alone) echo "$R/stage162/data/alone-probes.jsonl";;
    o1) echo "$OTHER/other-probes-1.jsonl";;
    o2) echo "$OTHER/other-probes-2.jsonl";;
    o3) echo "$BASE/other-probes-3.jsonl";;
    re) echo "$BASE/re-probes.jsonl";;
    *) echo "$BASE/more-probes-${1#more-}.jsonl";;
  esac
}
probes_of() {  # probes_of NAME: the answers a reader is asked for; in a trial those of the first bytes of the text
  if [ $BYTES = 0 ]; then
    all_probes_of $1
  else
    echo "$DATA/probes/$1.jsonl"
  fi
}
school_of() {  # school_of FILE: the school text of a file (nq and nq-few go to the same school)
  case "${1%-few}" in
    nq) echo more-1;;
    hotpot) echo more-2;;
    news) echo more-3;;
    re) echo re;;
  esac
}
taught() { grep -q "TUNE210 done" $LOGS/tune-$1.log 2>/dev/null && [ -s $DATA/heads/$1.pt ]; }
all_taught() { local k; for k in $FILES; do taught $k || return 1; done; }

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
  say "the five texts are the texts named in README: the schools hold $(grep -c "" $BASE/more-probes-1.jsonl)," \
    "$(grep -c "" $BASE/more-probes-2.jsonl), $(grep -c "" $BASE/more-probes-3.jsonl) and" \
    "$(grep -c "" $BASE/re-probes.jsonl) questions, the test of NewsQA $(grep -c "" $BASE/other-probes-3.jsonl);" \
    "the answers stand where they stood in stage 218"
fi

states() {  # states NAME: the cell of stage 216 reads the text beside the dictionary
  local name=$1
  [ -e $DATA/states/$name/done ] && return 0
  MX_RESULTS=$R OMP_NUM_THREADS=$TH python3 $R/stage216/cell216.py states --cell $CELL --kind mix \
    --vectors $VECTORS --text "$(text_of $name)" --probes "$(all_probes_of $name)" --out $DATA/states/$name \
    --bytes $BYTES --device cpu > $LOGS/states-$name.log 2>&1
  [ -e $DATA/states/$name/done ] || { echo "cell216.py states failed: $LOGS/states-$name.log"; return 1; }
  say "$name: $(grep "CELL216 " $LOGS/states-$name.log | tail -n 1 | sed 's/.*CELL216 //' | cut -c1-200)"
}
collect() {  # collect NAME: what the reader takes of a text
  local name=$1
  grep -q "FREE186 collect " $LOGS/collect-$name.log 2>/dev/null && [ -s $DATA/cache/$name.npz ] && return 0
  if [ $BYTES != 0 ]; then
    python3 -c 'import json, sys
limit = int(sys.argv[3]) - 2000
with open(sys.argv[1]) as fh, open(sys.argv[2], "w") as out:
    out.writelines(line for line in fh if (lambda p: p["at"] + p["length"] < limit)(json.loads(line)))' \
      "$(all_probes_of $name)" $DATA/probes/$name.jsonl $BYTES || return 1
  fi
  OMP_NUM_THREADS=1 python3 $R/stage186/free186.py collect --prefix --relative --counts $COUNTS \
    --states $DATA/states/$name --probes "$(probes_of $name)" --out $DATA/cache/$name.npz \
    > $LOGS/collect-$name.log 2>&1
  grep -q "FREE186 collect " $LOGS/collect-$name.log && [ -s $DATA/cache/$name.npz ] \
    || { echo "free186.py collect failed: $LOGS/collect-$name.log"; return 1; }
  say "$name: $(grep "FREE186 collect " $LOGS/collect-$name.log | sed 's/.*FREE186 collect //' | cut -c1-150)"
}
reading() {  # reading NAME...: the texts are read by the cell and collected
  local name
  for name in "$@"; do
    states $name || return 1
    collect $name || return 1
  done
}
tune() {  # tune FILE: the reader of stage 216 goes to school on one set (the whole school, or its first answers)
  local file=$1 s steps
  taught $file && return 0
  s=$(school_of $file)
  case "$file" in
    *-few) steps=$STEPS_FEW;;
    *) steps=$STEPS_ALL;;
  esac
  OMP_NUM_THREADS=$(( TH > 1 ? TH / 2 : 1 )) python3 $R/stage210/tune210.py --span $READER --counts $COUNTS \
    --school $DATA/states/$s --school-cache $DATA/cache/$s.npz --dev $DATA/states/alone \
    --dev-cache $DATA/cache/alone.npz --gold $GOLD $steps --device cpu --out $DATA/heads/$file.pt \
    > $LOGS/tune-$file.log 2>&1
  taught $file || { echo "the school failed: $LOGS/tune-$file.log"; return 1; }
}
both() {  # both FILE FILE: two files are taught side by side
  local p1 p2
  tune $1 &
  p1=$!
  tune $2 &
  p2=$!
  wait $p1 $p2
  taught $1 && taught $2
}
pair() {  # pair KIND KIND: the two school texts are read, the four files are taught two by two, the texts leave
  local a=$1 b=$2 k
  if ! taught $a || ! taught $b || ! taught $a-few || ! taught $b-few; then
    [ "$(disk_mb)" -ge "${MX_DISK:-4500}" ] || { echo "only $(disk_mb) MB of disk, a pair of schools asks for 4500"; return 1; }
    reading $(school_of $a) $(school_of $b) || return 1
    both $a $b
    both $a-few $b-few
  fi
  for k in $a $b $a-few $b-few; do
    taught $k || { echo "the school failed: $LOGS/tune-$k.log"; return 1; }
    say "$k: $(grep "TUNE210 on" $LOGS/tune-$k.log | sed 's/.*is taught further on/taught further on/' \
      | sed 's/; the [0-9]* answers of the dev half.*//' | cut -c1-300)"
    grep "^epoch \|^TUNE210 done" $LOGS/tune-$k.log | tail -n 2 | cut -c1-260 | while read -r line; do
      say "$k: $line"
    done
  done
  for k in $a $b; do
    gone $DATA/states/$(school_of $k) || return 1
    gone $DATA/cache/$(school_of $k).npz || return 1
  done
}

# 2. the questions of SQuAD alone under their pages (the files look at the home while they are taught), the schools
if ! all_taught; then
  [ "$(disk_mb)" -ge "${MX_DISK:-7000}" ] || { echo "only $(disk_mb) MB of disk, the stage asks for 7000"; exit 1; }
fi
reading alone || exit 1
pair nq hotpot || exit 1
pair news re || exit 1

# 3. the texts that are asked
reading o1 o2 o3 || exit 1

# 4. the nine readers answer
answer() {  # answer NAME HEAD TEXT
  local out=$DATA/answers/$1.$3.jsonl log=$LOGS/read-$1-$3.log
  grep -q "SPAN177 .* reads " $log 2>/dev/null && [ -s $out ] && return 0
  OMP_NUM_THREADS=$TH python3 $R/stage177/span177.py read --span $2 --counts $COUNTS --states $DATA/states/$3 \
    --cache $DATA/cache/$3.npz --device cpu --out $out $PART > $log 2>&1
  grep -q "SPAN177 .* reads " $log && [ -s $out ] || { echo "the reading failed: $log"; return 1; }
  say "$1: $(grep "SPAN177 .* reads " $log | sed 's/.* reads /reads /' | cut -c1-170)"
}
for text in alone o1 o2 o3; do
  answer cell $READER $text || exit 1
  for k in $FILES; do
    answer $k $DATA/heads/$k.pt $text || exit 1
  done
done
# the reader of stage 216 answers here as it did there: the cell, the dictionary and the texts are the same (in a
# trial the texts are cut short and the number is printed only)
python3 -c 'import json, sys
same = total = 0
for t in ("alone", "o1", "o2"):
    was = {}
    with open("%s/reader.%s.jsonl" % (sys.argv[1], t)) as fh:
        for line in fh:
            a = json.loads(line)
            was[a["uuid"]] = a["answer"]
    with open("%s/cell.%s.jsonl" % (sys.argv[2], t)) as fh:
        for line in fh:
            a = json.loads(line)
            total += 1
            same += was[a["uuid"]] == a["answer"]
print("the reader of stage 216 gives the answer it gave there at %d of %d questions" % (same, total))
sys.exit(0 if total and (same >= 0.995 * total or sys.argv[3] != "0") else 1)' $RUNG/answers $DATA/answers $BYTES \
  > $LOGS/same-cell.txt 2>&1 \
  || { echo "the reader does not answer as in stage 216: $LOGS/same-cell.txt"; cat $LOGS/same-cell.txt; exit 1; }
say "$(cat $LOGS/same-cell.txt)"

# 5. the routes and the rules
decide() {  # decide PART OUT [--trial]
  python3 -I -B whole225.py decide --questions $FULL/questions.npz --pages $SMALLER/pages.npz --law $LAW \
    --part $1 --answers $DATA/answers --none-all $FULL/answers --none-few $SMALLER/answers \
    --gold-news $FULL/gold-3.json --gpt-home ${GPT%% *} --gpt-other ${GPT#* } $3 > $LOGS/$2.txt 2> $LOGS/$2.err \
    || { echo "whole225.py decide failed: $LOGS/$2.err"; cat $LOGS/$2.txt; tail -n 5 $LOGS/$2.err; return 1; }
  cat $LOGS/$2.txt
}
decide dev dev $TRIAL || exit 1
if [ "${MX_SMALL:-0}" = 1 ]; then
  say "run225 small done: the first $BYTES bytes of the texts, one short epoch a file, the dev parts only"
  exit 0
fi
decide test decision || exit 1
# the run ended well: the texts and the states are removed (they are made again in minutes)
for name in more8-1 more8-2 more8-3 re8 other8-3 states cache; do
  gone $BASE/$name || exit 1
done
say "run225 done"
