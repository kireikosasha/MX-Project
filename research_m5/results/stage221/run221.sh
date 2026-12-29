#!/bin/bash
# Stage 221: the dictionary counted on the spot and the number of threads.  Stage 220: the light device of the
# notebook (the dictionary counted from the first 90 MB of the library, the reader w090 of stage 212) answered its
# pages as the heavy one did, but the dictionary it had counted on one thread was not the file of stage 201 number
# for number (that file was counted on four threads; a number of the file is kept in 16 bits).  Here the dictionary is
# counted again on four threads, on one and on two (kind201.py, as the notebook counts it), every dictionary is
# compared with the file number by number, and the reader w090 reads over each the questions of the dev parts: SQuAD
# alone under its page and the five other sets of stage 188.  Nothing is taught.  decide221.py reads the rules of
# README: does the number of threads matter to the answers.
#
#   MX_ENWIK8    the library the dictionary is counted from: enwik8 (its first 90 MB)
#   MX_THREADS   the numbers of threads next to four (default: 1 2)
#   MX_DISK      MB of free disk the run needs (default 2500: the states of one text at a time)
#   MX_SMALL=1   a trial: a dictionary of the first 5 MB, the first 400000 bytes of the texts, all in data-small and
#                logs-small; there is no file to compare with (the dictionary of four threads stands for it) and no
#                rule is read (MX_BYTES: a trial on less)
ENWIK8=${MX_ENWIK8:?the file enwik8}
THREADS=${MX_THREADS:-1 2}
cd "$(dirname "$0")" || exit 1
R=${MX_RESULTS:-..}   # the folder of the stages (a trial stands elsewhere)
COUNTS=$R/stage146/data/word-counts.npz
OTHER=$R/stage188/data
READER=$R/stage212/data/heads/w090.pt
FILE=$R/stage201/data/vectors/counted-00090.npz
WAS=$R/stage212/data/answers   # w090.alone.jsonl, w090.o1.jsonl, w090.o2.jsonl: the reader over the file
if [ "${MX_SMALL:-0}" = 1 ]; then
  DATA=data-small; LOGS=logs-small; SIZE=5; BYTES=${MX_BYTES:-400000}; TRIAL="--trial"
else
  DATA=data; LOGS=logs; SIZE=90; BYTES=0; TRIAL=""
fi
NAME=$(printf "counted-%05d.npz" $SIZE)
for f in "$ENWIK8" "$COUNTS" "$READER" "$FILE" "$WAS/w090.alone.jsonl" "$WAS/w090.o1.jsonl" "$WAS/w090.o2.jsonl" \
         "$R/stage201/kind201.py" "$R/stage208/enc208.py" "$R/stage186/free186.py" "$R/stage177/span177.py" \
         "$R/stage162/data/alone8" "$R/stage162/data/alone-probes.jsonl" "$OTHER/other8-1" "$OTHER/other8-2" \
         "$OTHER/other-probes-1.jsonl" "$OTHER/other-probes-2.jsonl" "$OTHER/gold.json" \
         "$R/stage175/data/gold.json" "$R/stage186/logs/check-agree.log"; do
  [ -s "$f" ] || { echo "$f is not there"; exit 1; }
done
grep -q "FREE186 agree: the same answer at" $R/stage186/logs/check-agree.log \
  || { echo "the check of the collect without pointers (stage 186) has not passed"; exit 1; }
mkdir -p $DATA/answers $DATA/cache $DATA/probes $DATA/states $LOGS || exit 1
say() { echo "$(date -u +%H:%M:%S) $*"; }
disk_mb() { df --output=avail -BM . | tail -1 | tr -dc 0-9; }
gone() {  # gone PATH TAIL...: a folder or a file of this stage is removed, when its path ends as one of the tails
  python3 -c 'import os, shutil, sys
path = os.path.abspath(sys.argv[1])
assert "/stage221/" in path and any(path.endswith(tail) for tail in sys.argv[2:]), path
if os.path.isdir(path):
    shutil.rmtree(path)
elif os.path.exists(path):
    os.remove(path)' "$@"
}
text_of() {  # text_of NAME: the text
  case "$1" in
    alone) echo "$R/stage162/data/alone8";;
    o1) echo "$OTHER/other8-1";;
    o2) echo "$OTHER/other8-2";;
  esac
}
all_probes_of() {  # all_probes_of NAME: where the answers stand in the whole text
  case "$1" in
    alone) echo "$R/stage162/data/alone-probes.jsonl";;
    o1) echo "$OTHER/other-probes-1.jsonl";;
    o2) echo "$OTHER/other-probes-2.jsonl";;
  esac
}
probes_of() {  # probes_of NAME: the answers the reader is asked for; in a trial those of the first bytes of the text
  if [ $BYTES = 0 ]; then
    all_probes_of $1
  else
    echo "$DATA/probes/$1.jsonl"
  fi
}
free=$(disk_mb)
[ "$free" -ge "${MX_DISK:-2500}" ] || { echo "the disk has $free MB, the run needs ${MX_DISK:-2500}"; exit 1; }

# 1. the dictionary, counted as the notebook counts it (own214.sh), on four threads and on the others
for t in 4 $THREADS; do
  if ! [ -s $DATA/vectors-$t/$NAME ]; then
    t0=$(date +%s)
    OMP_NUM_THREADS=$t python3 $R/stage201/kind201.py vectors --text "$ENWIK8" --sizes $SIZE --chunk $SIZE \
      --out $DATA/vectors-$t > $LOGS/vectors-$t.log 2>&1 \
      && grep -q "KIND201 vectors: .* get a vector" $LOGS/vectors-$t.log && [ -s $DATA/vectors-$t/$NAME ] \
      || { echo "kind201.py failed: $LOGS/vectors-$t.log"; tail -n 3 $LOGS/vectors-$t.log; exit 1; }
    echo "$(( $(date +%s) - t0 ))" > $DATA/vectors-$t/seconds
  fi
  say "threads $t, $(cat $DATA/vectors-$t/seconds) seconds: $(grep "KIND201 vectors: .* get a vector" \
    $LOGS/vectors-$t.log | sed 's/.*KIND201 vectors: //' | cut -c1-120)"
done

# 2. the reader w090 over every dictionary: the dev parts of the three texts.  What a reader takes of a text does not
#    depend on the states: it is collected once, with the first states made.
for t in 4 $THREADS; do
  for name in alone o1 o2; do
    grep -q "SPAN177 w090.pt reads " $LOGS/read-$t-$name.log 2>/dev/null && [ -s $DATA/answers/t$t.$name.jsonl ] \
      && continue
    MX_RESULTS=$R OMP_NUM_THREADS=2 python3 $R/stage208/enc208.py states --kind words \
      --vectors $DATA/vectors-$t/$NAME --text "$(text_of $name)" --out $DATA/states/$t-$name --bytes $BYTES \
      > $LOGS/states-$t-$name.log 2>&1
    [ -e $DATA/states/$t-$name/done ] || { echo "enc208.py failed: $LOGS/states-$t-$name.log"; exit 1; }
    if ! { grep -q "FREE186 collect " $LOGS/collect-$name.log 2>/dev/null && [ -s $DATA/cache/$name.npz ]; }; then
      if [ $BYTES != 0 ]; then
        python3 -c 'import json, sys
limit = int(sys.argv[3]) - 2000
with open(sys.argv[1]) as fh, open(sys.argv[2], "w") as out:
    out.writelines(line for line in fh if (lambda p: p["at"] + p["length"] < limit)(json.loads(line)))' \
          "$(all_probes_of $name)" $DATA/probes/$name.jsonl $BYTES || exit 1
      fi
      OMP_NUM_THREADS=1 python3 $R/stage186/free186.py collect --prefix --relative --counts $COUNTS \
        --states $DATA/states/$t-$name --probes "$(probes_of $name)" --out $DATA/cache/$name.npz \
        > $LOGS/collect-$name.log 2>&1
      grep -q "FREE186 collect " $LOGS/collect-$name.log && [ -s $DATA/cache/$name.npz ] \
        || { echo "free186.py collect failed: $LOGS/collect-$name.log"; exit 1; }
    fi
    OMP_NUM_THREADS=1 python3 $R/stage177/span177.py read --span $READER --counts $COUNTS \
      --states $DATA/states/$t-$name --cache $DATA/cache/$name.npz --device cpu \
      --out $DATA/answers/t$t.$name.jsonl --part dev > $LOGS/read-$t-$name.log 2>&1
    grep -q "SPAN177 w090.pt reads " $LOGS/read-$t-$name.log && [ -s $DATA/answers/t$t.$name.jsonl ] \
      || { echo "span177.py read failed: $LOGS/read-$t-$name.log"; tail -n 3 $LOGS/read-$t-$name.log; exit 1; }
    gone $DATA/states/$t-$name /stage221/$DATA/states/$t-$name || exit 1
    say "threads $t, $name: $(grep "SPAN177 w090.pt reads " $LOGS/read-$t-$name.log | sed 's/.*reads //' | cut -c1-110)"
  done
done

# 3. the decision
python3 -I -B decide221.py --data $DATA --file "$FILE" --was "$WAS" --threads 4 $THREADS --size $SIZE \
  --probes "$(probes_of alone)" "$(probes_of o1)" "$(probes_of o2)" --gold $R/stage175/data/gold.json \
  $OTHER/gold.json $TRIAL > $LOGS/decision.txt 2> $LOGS/decision.err \
  || { echo "decide221.py failed: $LOGS/decision.err"; cat $LOGS/decision.txt; tail -n 5 $LOGS/decision.err; exit 1; }
cat $LOGS/decision.txt
# the run ended well: the dictionaries, the states and what was collected are removed (made again in minutes)
for t in 4 $THREADS; do
  gone $DATA/vectors-$t /stage221/$DATA/vectors-$t || exit 1
done
gone $DATA/states /stage221/$DATA/states || exit 1
gone $DATA/cache /stage221/$DATA/cache || exit 1
say "run221 done"
