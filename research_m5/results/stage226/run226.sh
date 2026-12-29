#!/bin/bash
# Stage 226: do the kinds a reader knows make the next kind cheaper?  Stage 224: words (the reader of the device
# with no net, taught on the questions of SQuAD only) taught further on the first 256 answers of a set gets about
# a half of what the whole school of the set gives.  Here the reader that takes the 256 examples has been to more
# schools: for every set X of the four (NaturalQuestionsShort, HotpotQA, NewsQA, RelationExtraction) words is
# taught further on the whole schools of the three OTHER sets mixed with the first 3 000 questions of the home
# school (tune210.py of stage 210 as it is, the mix of stage 219) -- the reader base-X, which has seen no question
# of X; then base-X is taught further on the first 256 answers of X, as words was in stage 224 (--take 256: 64
# steps) -- the file X-few.  The eight readers answer the questions stage 218 asked; loo226.py reads the rules of
# README next to words, to its files of 256 examples (stage 224) and of the whole schools (stage 218).  The steps
# can be repeated.
#
#   MX_ENWIK8    the path of enwik8
#   MX_SQUAD     the folder with train-v1.1.json and dev-v1.1.json
#   MX_TRAIN     the folder with the training sets of MRQA (NAME.jsonl.gz)
#   MX_SETS      the folder with the development sets of MRQA
#   MX_SMALL=1   a trial: the texts are made as in the run and stay for it; the first 400 000 bytes of every text
#                are read, every reader is taught one short epoch, the dev parts only are answered, in data-small
#                and logs-small; no rule
#   MX_BYTES     how many bytes of every text the trial reads (400000)
#   MX_THREADS   the threads of a step (4)
#   MX_DISK      MB of free disk asked for before the states are made (9000)
E8=${MX_ENWIK8:?the path of enwik8}
SQUAD=${MX_SQUAD:?the folder with the files of SQuAD}
TRAIN=${MX_TRAIN:?the folder with the training sets of MRQA}
SETS=${MX_SETS:?the folder with the development sets of MRQA}
cd "$(dirname "$0")" || exit 1
R=${MX_RESULTS:-..}
COUNTS=$R/stage146/data/word-counts.npz
VECTORS=$R/stage201/data/vectors/counted-00900.npz
WORDS=$R/stage208/data/heads/words.pt
GOLD=$R/stage175/data/gold.json
OTHER=$R/stage188/data
HOME8=$R/stage164/data/shuf8
REPLAY=3000
FULL=$R/stage218/data   # the questions, the places of the answers; the answers of the files of the whole schools
SMALLER=$R/stage224/data  # the answers of the files of 256 examples taught from words
LAW=$R/stage222/law.json
FEW=256
TH=${MX_THREADS:-4}
BASE=data   # the texts: the trial and the run both stand on them
BLOGS=logs
if [ "${MX_SMALL:-0}" = 1 ]; then
  DATA=data-small; LOGS=logs-small; PART="--part dev"; TRIAL="--trial"; BYTES=${MX_BYTES:-400000}
  STEPS_BASE="--steps 2 --epochs 1"; STEPS_FEW="--take $FEW --steps 2 --epochs 1"
else
  DATA=data; LOGS=logs; PART=""; TRIAL=""; BYTES=0; STEPS_BASE=""; STEPS_FEW="--take $FEW"
fi
KINDS="nq hotpot news re"
# the texts, as they are named in README (more8-1, more8-2, more8-3 of stage 199; re8 and other8-3 of stage 218)
WANT="more8-1 7d17996d31d63cec13e412c9e638a74a440b1dc4d031a21d7a4795a8f28447bc
more8-2 ee0cdcee59d6f87fcb3cd11a442d0ce201294ef3b35749d37f2697ab6879c154
more8-3 1a2bbc666a413d1d72c58bedbf542da573ce2388418f98539d26d32513ca4478
re8 ed363a4dced1bcb23f4de2c914fb68974f4fa45fb0eb0e91e8aaa5a5e08375a3
other8-3 dd62e8d2c6658bb8b03ed166353ce424c802ced1602ae12cd7df5fd8f9b14770"
for f in "$E8" "$SQUAD/train-v1.1.json" "$SQUAD/dev-v1.1.json" "$COUNTS" "$VECTORS" "$WORDS" "$GOLD" "$HOME8" \
         "$R/stage164/data/shuf-probes.jsonl" "$R/stage162/data/alone8" "$R/stage162/data/alone-probes.jsonl" \
         "$OTHER/other8-1" "$OTHER/other8-2" "$OTHER/other-probes-1.jsonl" "$OTHER/other-probes-2.jsonl" \
         "$OTHER/gold.json" "$R/stage186/logs/check-agree.log" "$R/stage199/text199.py" "$R/stage218/text218.py" \
         "$R/stage210/tune210.py" "$R/stage222/page222.py" "$FULL/questions.npz" "$FULL/gold-3.json" \
         "$SMALLER/pages.npz" "$LAW" "$FULL/more-probes-1.jsonl" "$FULL/more-probes-2.jsonl" "$FULL/more-probes-3.jsonl" \
         "$FULL/re-probes.jsonl" "$FULL/other-probes-3.jsonl"; do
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
assert "/stage226/data" in path and path.count("/stage226/") == 1, path
if os.path.isdir(path):
    shutil.rmtree(path)
elif os.path.exists(path):
    os.remove(path)' "$1"
}
text_of() {  # text_of NAME: the text
  case "$1" in
    alone) echo "$R/stage162/data/alone8";;
    home) echo "$HOME8";;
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
    home) echo "$BASE/home-probes.jsonl";;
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
school_of() {  # school_of KIND: the school text of a kind
  case "$1" in
    nq) echo more-1;;
    hotpot) echo more-2;;
    news) echo more-3;;
    re) echo re;;
  esac
}
taught() { grep -q "TUNE210 done" $LOGS/tune-$1.log 2>/dev/null && [ -s $DATA/heads/$1.pt ]; }
all_taught() { local k; for k in $KINDS; do taught base-$k && taught $k-few || return 1; done; }

# 1. the texts: the three school texts of stage 199, the school of RelationExtraction, the test of NewsQA; the
#    rehearsal: the first questions of the home school (as in stage 219)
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
if ! [ -s $BASE/home-probes.jsonl ]; then
  python3 -c 'import json, sys
seen, out = set(), []
with open(sys.argv[1]) as fh:
    for line in fh:
        p = json.loads(line)
        if p["split"] != "test":
            continue
        if p["uuid"] not in seen and len(seen) == int(sys.argv[3]):
            break
        seen.add(p["uuid"])
        out.append(line)
assert len(seen) == int(sys.argv[3]), len(seen)
with open(sys.argv[2], "w") as fh:
    fh.writelines(out)
print("the rehearsal: the first %d questions of the home school, %d answers" % (len(seen), len(out)))' \
    $R/stage164/data/shuf-probes.jsonl $BASE/home-probes.jsonl $REPLAY > $BLOGS/home-probes.log 2>&1 \
    || { echo "the rehearsal was not made: $BLOGS/home-probes.log"; exit 1; }
  say "$(cat $BLOGS/home-probes.log)"
fi

states() {  # states NAME: what no net says of every place of a text
  local name=$1
  [ -e $DATA/states/$name/done ] && return 0
  MX_RESULTS=$R OMP_NUM_THREADS=$TH python3 $R/stage208/enc208.py states --kind words --vectors $VECTORS \
    --text "$(text_of $name)" --out $DATA/states/$name --bytes $BYTES > $LOGS/states-$name.log 2>&1
  [ -e $DATA/states/$name/done ] || { echo "enc208.py failed: $LOGS/states-$name.log"; return 1; }
  say "$name: $(grep "ENC208 " $LOGS/states-$name.log | sed 's/.*ENC208 //' | cut -c1-200)"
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
reading() {  # reading NAME...: the texts are read (no net) and collected
  local name
  for name in "$@"; do
    states $name || return 1
    collect $name || return 1
  done
}
told() {  # told FILE: what the school of a reader printed
  say "$1: $(grep "TUNE210 on" $LOGS/tune-$1.log | sed 's/.*is taught further on/taught further on/' \
    | sed 's/; the [0-9]* answers of the dev half.*//' | cut -c1-360)"
  grep "^epoch \|^TUNE210 done" $LOGS/tune-$1.log | tail -n 2 | cut -c1-260 | while read -r line; do
    say "$1: $line"
  done
}
base() {  # base KIND: words goes to the whole schools of the three other kinds mixed with the rehearsal of the home
  local kind=$1 k schools="" caches=""
  taught base-$kind && return 0
  for k in $KINDS; do
    [ $k = $kind ] && continue
    schools="$schools $DATA/states/$(school_of $k)"
    caches="$caches $DATA/cache/$(school_of $k).npz"
  done
  OMP_NUM_THREADS=$(( TH > 1 ? TH / 2 : 1 )) python3 $R/stage210/tune210.py --span $WORDS --counts $COUNTS \
    --school $schools $DATA/states/home --school-cache $caches $DATA/cache/home.npz \
    --dev $DATA/states/alone --dev-cache $DATA/cache/alone.npz --gold $GOLD $STEPS_BASE --device cpu \
    --out $DATA/heads/base-$kind.pt > $LOGS/tune-base-$kind.log 2>&1
  taught base-$kind || { echo "the school failed: $LOGS/tune-base-$kind.log"; return 1; }
}
bases() {  # bases KIND KIND: two readers of three kinds are taught side by side
  local p1 p2
  base $1 &
  p1=$!
  base $2 &
  p2=$!
  wait $p1 $p2
  taught base-$1 && taught base-$2 || return 1
  told base-$1
  told base-$2
}
few() {  # few KIND: base-KIND goes to school on the first answers of the kind it has not seen
  local kind=$1 s
  taught $kind-few && return 0
  s=$(school_of $kind)
  OMP_NUM_THREADS=$(( TH > 1 ? TH / 2 : 1 )) python3 $R/stage210/tune210.py --span $DATA/heads/base-$kind.pt \
    --counts $COUNTS --school $DATA/states/$s --school-cache $DATA/cache/$s.npz --dev $DATA/states/alone \
    --dev-cache $DATA/cache/alone.npz --gold $GOLD $STEPS_FEW --device cpu --out $DATA/heads/$kind-few.pt \
    > $LOGS/tune-$kind-few.log 2>&1
  taught $kind-few || { echo "the school failed: $LOGS/tune-$kind-few.log"; return 1; }
}
both() {  # both KIND KIND: two files of 256 examples are taught side by side
  local p1 p2
  few $1 &
  p1=$!
  few $2 &
  p2=$!
  wait $p1 $p2
  taught $1-few && taught $2-few || return 1
  told $1-few
  told $2-few
}

# 2. the questions of SQuAD alone under their pages (the readers look at the home while they are taught), the
#    rehearsal and the four schools; the four readers of three kinds, two by two; the four files, two by two
if ! all_taught; then
  [ "$(disk_mb)" -ge "${MX_DISK:-9000}" ] || { echo "only $(disk_mb) MB of disk, the stage asks for 9000"; exit 1; }
  reading alone home more-1 more-2 more-3 re || exit 1
  bases nq hotpot || exit 1
  bases news re || exit 1
  both nq hotpot || exit 1
  both news re || exit 1
fi
for name in home more-1 more-2 more-3 re; do
  gone $DATA/states/$name || exit 1
  gone $DATA/cache/$name.npz || exit 1
done

# 3. the texts that are asked
reading alone o1 o2 o3 || exit 1

# 4. the eight readers answer
answer() {  # answer NAME HEAD TEXT
  local out=$DATA/answers/$1.$3.jsonl log=$LOGS/read-$1-$3.log
  grep -q "SPAN177 .* reads " $log 2>/dev/null && [ -s $out ] && return 0
  OMP_NUM_THREADS=$TH python3 $R/stage177/span177.py read --span $2 --counts $COUNTS --states $DATA/states/$3 \
    --cache $DATA/cache/$3.npz --device cpu --out $out $PART > $log 2>&1
  grep -q "SPAN177 .* reads " $log && [ -s $out ] || { echo "the reading failed: $log"; return 1; }
  say "$1: $(grep "SPAN177 .* reads " $log | sed 's/.* reads /reads /' | cut -c1-170)"
}
for text in alone o1 o2 o3; do
  for k in $KINDS; do
    answer base-$k $DATA/heads/base-$k.pt $text || exit 1
    answer $k-few $DATA/heads/$k-few.pt $text || exit 1
  done
done

# 5. the rules
decide() {  # decide PART OUT [--trial]
  python3 -I -B loo226.py decide --questions $FULL/questions.npz --pages $SMALLER/pages.npz --law $LAW --part $1 \
    --answers $DATA/answers --none-all $FULL/answers --none-few $SMALLER/answers --gold-news $FULL/gold-3.json $3 \
    > $LOGS/$2.txt 2> $LOGS/$2.err \
    || { echo "loo226.py decide failed: $LOGS/$2.err"; cat $LOGS/$2.txt; tail -n 5 $LOGS/$2.err; return 1; }
  cat $LOGS/$2.txt
}
decide dev dev $TRIAL || exit 1
if [ "${MX_SMALL:-0}" = 1 ]; then
  say "run226 small done: the first $BYTES bytes of the texts, one short epoch a reader, the dev parts only"
  exit 0
fi
decide test decision || exit 1
# the run ended well: the texts and the states are removed (they are made again in minutes)
for name in more8-1 more8-2 more8-3 re8 other8-3 states cache; do
  gone $BASE/$name || exit 1
done
say "run226 done"
