#!/bin/bash
# Stage 229: a skill kept as a memory of examples.  The device with no net (enc208.py of stage 208; its reader words
# was taught on the questions of SQuAD).  Stage 224 taught words further on the first 256 answers of a set: a file of
# skill.  Here nothing is taught: words reads the pages of the same 256 examples as it is, and keep229.py keeps of
# every example what the reader holds of the right run and of its first wrong runs, and what the words of the
# question and of the answer say.  Four memories: NaturalQuestionsShort, HotpotQA, NewsQA (the school texts of stage
# 199) and RelationExtraction (re8 of text218.py); for reading, memories of 64 and of 1024 examples of the same sets,
# and one memory of the five kinds (with the first 256 questions of the school text of SQuAD, shuf8 of stage 164).
# How much the nearest runs and the nearest questions weigh is chosen on every memory itself.  The memories answer
# the questions of SQuAD alone under their pages, the two texts of stage 188 and the questions of the development
# file of NewsQA (other8-3); keep229.py reads the rules of README next to the files of stage 224 and the files of
# the whole schools (stage 218).  The steps can be repeated.
#
#   MX_ENWIK8    the path of enwik8
#   MX_TRAIN     the folder with the training sets of MRQA (NAME.jsonl.gz)
#   MX_SETS      the folder with the development sets of MRQA
#   MX_SMALL=1   a trial: the texts are made as in the run and stay for it; the first 400 000 bytes of every text
#                are read, the dev parts only are answered, in data-small and logs-small; no rule
#   MX_BYTES     how many bytes of every text the trial reads (400000)
#   MX_THREADS   the threads of a step (4)
#   MX_DISK      MB of free disk asked for before the states are made (4500)
E8=${MX_ENWIK8:?the path of enwik8}
TRAIN=${MX_TRAIN:?the folder with the training sets of MRQA}
SETS=${MX_SETS:?the folder with the development sets of MRQA}
cd "$(dirname "$0")" || exit 1
R=${MX_RESULTS:-..}
export MX_RESULTS=$R
COUNTS=$R/stage146/data/word-counts.npz
VECTORS=$R/stage201/data/vectors/counted-00900.npz
WORDS=$R/stage208/data/heads/words.pt
OTHER=$R/stage188/data
FULL=$R/stage218/data   # the questions, the places of the answers and the answers of the files of the whole schools
FILES=$R/stage224/data  # the answers of the files of 256 examples, the pages of the questions
LAW=$R/stage222/law.json
FEW=256
TH=${MX_THREADS:-4}
BASE=data   # the texts: the trial and the run both stand on them
BLOGS=logs
if [ "${MX_SMALL:-0}" = 1 ]; then
  DATA=data-small; LOGS=logs-small; PART="--part dev"; TRIAL="--trial"; BYTES=${MX_BYTES:-400000}
else
  DATA=data; LOGS=logs; PART=""; TRIAL=""; BYTES=0
fi
# the texts, as they are named in README (more8-1, more8-2, more8-3 of stage 199; re8 and other8-3 of stage 218)
WANT="more8-1 7d17996d31d63cec13e412c9e638a74a440b1dc4d031a21d7a4795a8f28447bc
more8-2 ee0cdcee59d6f87fcb3cd11a442d0ce201294ef3b35749d37f2697ab6879c154
more8-3 1a2bbc666a413d1d72c58bedbf542da573ce2388418f98539d26d32513ca4478
re8 ed363a4dced1bcb23f4de2c914fb68974f4fa45fb0eb0e91e8aaa5a5e08375a3
other8-3 dd62e8d2c6658bb8b03ed166353ce424c802ced1602ae12cd7df5fd8f9b14770"
for f in "$E8" "$COUNTS" "$VECTORS" "$WORDS" "$LAW" "$R/stage175/data/gold.json" \
         "$R/stage162/data/alone8" "$R/stage162/data/alone-probes.jsonl" "$OTHER/other8-1" "$OTHER/other8-2" \
         "$OTHER/other-probes-1.jsonl" "$OTHER/other-probes-2.jsonl" "$OTHER/gold.json" \
         "$R/stage164/data/shuf8" "$R/stage164/data/shuf-probes.jsonl" \
         "$R/stage186/logs/check-agree.log" "$R/stage199/text199.py" "$R/stage218/text218.py" \
         "$R/stage224/few224.py" "$R/stage222/page222.py" "$FULL/questions.npz" "$FULL/gold-3.json" \
         "$FULL/more-probes-1.jsonl" "$FULL/more-probes-2.jsonl" "$FULL/more-probes-3.jsonl" "$FULL/re-probes.jsonl" \
         "$FULL/other-probes-3.jsonl" "$FULL/answers/words.alone.jsonl" "$FULL/answers/nq.o1.jsonl" \
         "$FULL/answers/hotpot.o2.jsonl" "$FULL/answers/news.o3.jsonl" "$FULL/answers/re.o1.jsonl" \
         "$FILES/pages.npz" "$FILES/answers/words.alone.jsonl" "$FILES/answers/words.o1.jsonl" \
         "$FILES/answers/words.o2.jsonl" "$FILES/answers/words.o3.jsonl" "$FILES/answers/nq.o1.jsonl" \
         "$FILES/answers/hotpot.o2.jsonl" "$FILES/answers/news.o3.jsonl" "$FILES/answers/re.o1.jsonl"; do
  [ -s "$f" ] || { echo "$f is not there"; exit 1; }
done
grep -q "FREE186 agree: the same answer at" $R/stage186/logs/check-agree.log \
  || { echo "the check of the collect without pointers (stage 186) has not passed"; exit 1; }
mkdir -p $BASE $BLOGS $DATA/states $DATA/cache $DATA/mem $DATA/laws $DATA/answers $DATA/probes $LOGS || exit 1
export PYTHONDONTWRITEBYTECODE=1
say() { echo "$(date -u +%H:%M:%S) $*"; }
disk_mb() { df --output=avail -BM . | tail -1 | tr -dc 0-9; }
gone() {  # gone PATH: a folder or a file of the data of this stage is removed
  python3 -c 'import os, shutil, sys
path, here = os.path.abspath(sys.argv[1]), os.getcwd()
assert path.startswith(here + "/data/") or path.startswith(here + "/data-small/"), path
if os.path.isdir(path):
    shutil.rmtree(path)
elif os.path.exists(path):
    os.remove(path)' "$1"
}
text_of() {  # text_of NAME: the text
  case "$1" in
    alone) echo "$R/stage162/data/alone8";;
    home) echo "$R/stage164/data/shuf8";;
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
    home) echo "$R/stage164/data/shuf-probes.jsonl";;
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
    home) echo home;;
    nq) echo more-1;;
    hotpot) echo more-2;;
    news) echo more-3;;
    re) echo re;;
  esac
}
sizes_of() {  # sizes_of KIND: the memories of a kind, by the number of examples
  case "$1" in
    home) echo $FEW;;
    *) echo 64 $FEW 1024;;
  esac
}
own_of() {  # own_of KIND: the text that asks the questions of the set of a kind
  case "$1" in
    nq|re) echo o1;;
    hotpot) echo o2;;
    news) echo o3;;
  esac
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
if ! [ -e $BASE/texts-checked ]; then
  [ "$(disk_mb)" -ge "${MX_DISK:-4500}" ] || { echo "only $(disk_mb) MB of disk, the stage asks for 4500"; exit 1; }
fi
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

states() {  # states NAME: what no net says of every place of a text
  local name=$1
  [ -e $DATA/states/$name/done ] && return 0
  OMP_NUM_THREADS=$TH python3 $R/stage208/enc208.py states --kind words --vectors $VECTORS \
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
reading() {  # reading NAME: the text is read (no net) and collected
  states $1 || return 1
  collect $1 || return 1
}
left() {  # left NAME: the states of a text and what the reader took of it are removed
  gone $DATA/states/$1 || return 1
  gone $DATA/cache/$1.npz || return 1
  python3 -c 'import os, sys
if os.path.exists(sys.argv[1]):
    os.remove(sys.argv[1])' $LOGS/collect-$1.log
}

# 2. the memories: the school text of a kind is read by words as it is, its first examples are kept
remembered() { grep -q "KEEP229 remember" $LOGS/remember-$1.log 2>/dev/null && [ -s $DATA/mem/$1.npz ]; }
memory() {  # memory KIND
  local kind=$1 s n need=0
  s=$(school_of $kind)
  for n in $(sizes_of $kind); do remembered $kind-$n || need=1; done
  [ $need = 0 ] && return 0
  reading $s || return 1
  for n in $(sizes_of $kind); do
    remembered $kind-$n && continue
    OMP_NUM_THREADS=$TH python3 keep229.py remember --span $WORDS --counts $COUNTS --states $DATA/states/$s \
      --cache $DATA/cache/$s.npz --name $kind --take $n --out $DATA/mem/$kind-$n.npz \
      > $LOGS/remember-$kind-$n.log 2>&1
    remembered $kind-$n || { echo "keep229.py remember failed: $LOGS/remember-$kind-$n.log"; return 1; }
    say "$(grep "KEEP229 remember" $LOGS/remember-$kind-$n.log | sed 's/.*KEEP229 remember //' | cut -c1-420)"
  done
  left $s
}
for kind in home nq hotpot news re; do
  memory $kind || exit 1
done

# 3. the laws: how much the nearest runs and the nearest questions weigh, chosen on the memory itself
chosen() { grep -q "chosen by the neighbourhood" $LOGS/choose-$1.txt 2>/dev/null && [ -s $DATA/laws/$1.json ]; }
law() {  # law NAME MEMORY...
  local name=$1
  shift
  chosen $name && return 0
  OMP_NUM_THREADS=$TH python3 keep229.py choose --mem "$@" --out $DATA/laws/$name.json \
    > $LOGS/choose-$name.txt 2> $LOGS/choose-$name.err
  chosen $name || { echo "keep229.py choose failed: $LOGS/choose-$name.err"; tail -n 5 $LOGS/choose-$name.err; return 1; }
  say "$name: $(grep "chosen by the neighbourhood" $LOGS/choose-$name.txt | sed 's/^ *//' | cut -c1-330)"
}
POOL="$DATA/mem/home-$FEW.npz $DATA/mem/nq-$FEW.npz $DATA/mem/hotpot-$FEW.npz $DATA/mem/news-$FEW.npz $DATA/mem/re-$FEW.npz"
for kind in nq hotpot news re; do
  for n in $(sizes_of $kind); do
    law $kind-$n $DATA/mem/$kind-$n.npz || exit 1
  done
done
law pool $POOL || exit 1

# 4. the texts that are asked: a text is read, the memories answer, the text leaves
answer() {  # answer NAME LAW TEXT MEMORY...
  local name=$1 law=$2 text=$3
  shift 3
  local out=$DATA/answers/$name.$text.jsonl log=$LOGS/read-$name-$text.log
  grep -q "KEEP229 .* reads " $log 2>/dev/null && [ -s $out ] && return 0
  OMP_NUM_THREADS=$TH python3 keep229.py read --span $WORDS --counts $COUNTS --states $DATA/states/$text \
    --cache $DATA/cache/$text.npz --mem "$@" --law $DATA/laws/$law.json --out $out $PART > $log 2>&1
  grep -q "KEEP229 .* reads " $log && [ -s $out ] || { echo "the reading failed: $log"; return 1; }
  say "$name: $(grep "KEEP229 .* reads " $log | sed 's/.*KEEP229 [^ ]* with the memory of/the memory of/' | cut -c1-330)"
}
for text in alone o1 o2 o3; do
  [ -e $DATA/answers/$text.done ] && continue
  reading $text || exit 1
  for kind in nq hotpot news re; do
    answer mem-$kind $kind-$FEW $text $DATA/mem/$kind-$FEW.npz || exit 1
    if [ "$(own_of $kind)" = $text ]; then
      answer m64-$kind $kind-64 $text $DATA/mem/$kind-64.npz || exit 1
      answer m1024-$kind $kind-1024 $text $DATA/mem/$kind-1024.npz || exit 1
    fi
  done
  answer pool pool $text $POOL || exit 1
  left $text || exit 1
  touch $DATA/answers/$text.done
done

# 5. the rules
python3 -I -B keep229.py decide --questions $FULL/questions.npz --pages $FILES/pages.npz --law-route $LAW --part dev \
  --answers $DATA/answers --few $FILES/answers --all $FULL/answers --gold-news $FULL/gold-3.json $TRIAL \
  > $LOGS/dev.txt 2> $LOGS/dev.err \
  || { echo "keep229.py decide failed: $LOGS/dev.err"; cat $LOGS/dev.txt; tail -n 5 $LOGS/dev.err; exit 1; }
cat $LOGS/dev.txt
if [ "${MX_SMALL:-0}" = 1 ]; then
  say "run229 small done: the first $BYTES bytes of the texts, the dev parts only"
  exit 0
fi
python3 -I -B keep229.py decide --questions $FULL/questions.npz --pages $FILES/pages.npz --law-route $LAW --part test \
  --answers $DATA/answers --few $FILES/answers --all $FULL/answers --gold-news $FULL/gold-3.json \
  > $LOGS/decision.txt 2> $LOGS/decision.err \
  || { echo "keep229.py decide failed: $LOGS/decision.err"; cat $LOGS/decision.txt; tail -n 5 $LOGS/decision.err; exit 1; }
cat $LOGS/decision.txt
# the run ended well: the texts and the memories of the other sizes are removed (they are made again in minutes);
# the five memories of 256 examples stay
for name in more8-1 more8-2 more8-3 re8 other8-3 states cache; do
  gone $BASE/$name || exit 1
done
for kind in nq hotpot news re; do
  for n in 64 1024; do
    gone $DATA/mem/$kind-$n.npz || exit 1
  done
done
say "run229 done"
