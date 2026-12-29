#!/bin/bash
# Stage 211: the device with no net at its work.  Stage 208 taught the reader of the device over what can be said of
# a word with nothing taught (its vector counted from the library, its look, its letters, the signs before it) and
# asked it the questions alone under their own pages.  Here the same reader (words of stage 208, nothing is taught)
# is asked where the device with the cell was asked before:
#   sole   every question alone under the page a search over the words found first (sole8 of stage 168);
#   seek   the same under the page a search over the pieces of words found first (seek8 of stage 193);
#   edit   every question of the test half alone on its page three times: the paragraph as it is, with the answer
#          of another question where its answer stood, with a made-up string there (edit8 of stage 159);
#   alone  the questions alone under their own pages once more: the answers must be the answers of stage 208.
# decide211.py scores the answers by the rules of SQuAD next to the answers the device with the cell (blind of
# stage 177) and the reference (GPT-2 small of stage 165, it writes by itself) gave on the same texts, and reads
# the rules of README.  The steps can be repeated.
#
#   MX_SMALL=1   a trial: the first 400000 bytes of the test part of every text, in data-small and logs-small; no
#                rule is read (the reader has had its run on the test half in stage 208, and nothing is chosen here)
cd "$(dirname "$0")" || exit 1
R=..
COUNTS=$R/stage146/data/word-counts.npz
GOLD=$R/stage175/data/gold.json
VECTORS=$R/stage201/data/vectors/counted-00900.npz
HEAD=$R/stage208/data/heads/words.pt
FLOOR=$R/stage208/data/answers
TEXTS="alone sole seek edit"
if [ "${MX_SMALL:-0}" = 1 ]; then
  DATA=data-small; LOGS=logs-small; TRIAL="--trial"; BYTES=${MX_BYTES:-400000}
else
  DATA=data; LOGS=logs; TRIAL=""; BYTES=0
fi
text_of() {  # text_of NAME: the text
  case "$1" in
    alone) echo "$R/stage162/data/alone8";;
    sole) echo "$R/stage168/data/sole/sole8";;
    seek) echo "$R/stage193/data/seek8";;
    edit) echo "$R/stage159/data/edit8";;
  esac
}
all_probes_of() {  # all_probes_of NAME: where the answers stand in the whole text
  case "$1" in
    alone) echo "$R/stage162/data/alone-probes.jsonl";;
    sole) echo "$R/stage168/data/sole/sole-probes.jsonl";;
    seek) echo "$R/stage193/data/seek-probes.jsonl";;
    edit) echo "$R/stage159/data/edit-probes.jsonl";;
  esac
}
probes_of() {  # probes_of NAME: the answers the reader is asked for; in a trial those of the first bytes of the text
  if [ $BYTES = 0 ]; then
    all_probes_of $1
  else
    echo "$DATA/probes/$1.jsonl"
  fi
}
for f in "$COUNTS" "$GOLD" "$VECTORS" "$HEAD" "$FLOOR/words.alone.jsonl" "$R/stage208/enc208.py" \
         "$R/stage208/logs/decision.txt" "$R/stage186/logs/check-agree.log" \
         "$R/stage177/data/answers/blind.alone.jsonl" "$R/stage177/data/answers/blind.sole.jsonl" \
         "$R/stage193/data/answers/blind.seek.jsonl" "$R/stage183/data/answers/blind.edit.jsonl" \
         "$R/stage176/data/gpt176.alone.jsonl" "$R/stage176/data/gpt176.sole.jsonl" \
         "$R/stage193/data/gpt176.seek.jsonl" "$R/stage183/data/gpt176.edit.jsonl"; do
  [ -s "$f" ] || { echo "$f is not there"; exit 1; }
done
for name in $TEXTS; do
  [ -s "$(text_of $name)" ] && [ -s "$(all_probes_of $name)" ] || { echo "the text $name is not there"; exit 1; }
done
grep -q "FREE186 agree: the same answer at" $R/stage186/logs/check-agree.log \
  || { echo "the check of the collect without pointers (stage 186) has not passed"; exit 1; }
mkdir -p $DATA/states $DATA/cache $DATA/answers $DATA/probes $LOGS || exit 1
say() { echo "$(date -u +%H:%M:%S) $*"; }
disk_mb() { df --output=avail -BM . | tail -1 | tr -dc 0-9; }
gone() {  # gone PATH TAIL...: a folder or a file of this stage is removed, when its path ends as one of the tails
  python3 -c 'import os, shutil, sys
path = os.path.abspath(sys.argv[1])
assert "/stage211/" in path and any(path.endswith(tail) for tail in sys.argv[2:]), path
if os.path.isdir(path):
    shutil.rmtree(path)
elif os.path.exists(path):
    os.remove(path)' "$@"
}
states() {  # states NAME: what is said of the words of the text with no net
  [ -e $DATA/states/$1/done ] && return 0
  [ $BYTES != 0 ] || [ "$(disk_mb)" -ge ${MX_DISK:-1600} ] \
    || { echo "only $(disk_mb) MB of disk for the states of $1, ${MX_DISK:-1600} are needed"; return 1; }
  MX_RESULTS=$R OMP_NUM_THREADS=4 python3 $R/stage208/enc208.py states --kind words --vectors $VECTORS \
    --text "$(text_of $1)" --out $DATA/states/$1 --bytes $BYTES > $LOGS/states-$1.log 2>&1
  [ -e $DATA/states/$1/done ] || { echo "enc208.py failed: $LOGS/states-$1.log"; return 1; }
  say "$1: $(grep "ENC208 " $LOGS/states-$1.log | sed 's/.*ENC208 //' | cut -c1-260)"
}
collect() {  # collect NAME: what the reader takes of the text, with no pointer
  grep -q "FREE186 collect " $LOGS/collect-$1.log 2>/dev/null && [ -s $DATA/cache/$1.npz ] && return 0
  if [ $BYTES != 0 ]; then
    python3 -c 'import json, sys
limit = int(sys.argv[3]) - 2000
with open(sys.argv[1]) as fh, open(sys.argv[2], "w") as out:
    out.writelines(line for line in fh if (lambda p: p["at"] + p["length"] < limit)(json.loads(line)))' \
      "$(all_probes_of $1)" $DATA/probes/$1.jsonl $BYTES || return 1
  fi
  OMP_NUM_THREADS=1 python3 $R/stage186/free186.py collect --prefix --relative --counts $COUNTS \
    --states $DATA/states/$1 --probes "$(probes_of $1)" --out $DATA/cache/$1.npz > $LOGS/collect-$1.log 2>&1
  grep -q "FREE186 collect " $LOGS/collect-$1.log && [ -s $DATA/cache/$1.npz ] \
    || { echo "free186.py collect failed: $LOGS/collect-$1.log"; return 1; }
  say "$1: $(grep "FREE186 collect " $LOGS/collect-$1.log | sed 's/.*FREE186 collect //' | cut -c1-150)"
}
answered() { grep -q "SPAN177 words.pt reads " $LOGS/read-$1.log 2>/dev/null && [ -s $DATA/answers/words.$1.jsonl ]; }
answer() {  # answer NAME: the reader of stage 208 gives a run of words of the page
  answered $1 && return 0
  OMP_NUM_THREADS=4 python3 $R/stage177/span177.py read --span $HEAD --counts $COUNTS --states $DATA/states/$1 \
    --cache $DATA/cache/$1.npz --device cpu --out $DATA/answers/words.$1.jsonl > $LOGS/read-$1.log 2>&1
  answered $1 || { echo "the reading failed: $LOGS/read-$1.log"; return 1; }
  say "$1: $(grep "SPAN177 words.pt reads " $LOGS/read-$1.log | sed 's/.*SPAN177 words.pt reads //' | cut -c1-200)"
}

t0=$(date +%s)
for name in $TEXTS; do
  if answered $name; then
    say "$name: its answers are there"
    continue
  fi
  states $name || exit 1
  collect $name || exit 1
  answer $name || exit 1
  gone $DATA/states/$name /states/alone /states/sole /states/seek /states/edit || exit 1
done
say "the reader of stage 208 has answered on $(echo $TEXTS | wc -w) texts: $(( $(date +%s) - t0 )) seconds"

MX_RESULTS=$R python3 decide211.py --answers $DATA/answers --floor $FLOOR --gold $GOLD $TRIAL \
  --probes alone=$(all_probes_of alone) sole=$(all_probes_of sole) seek=$(all_probes_of seek) \
  edit=$(all_probes_of edit) \
  --cell alone=$R/stage177/data/answers/blind.alone.jsonl sole=$R/stage177/data/answers/blind.sole.jsonl \
  seek=$R/stage193/data/answers/blind.seek.jsonl edit=$R/stage183/data/answers/blind.edit.jsonl \
  --reference alone=$R/stage176/data/gpt176.alone.jsonl sole=$R/stage176/data/gpt176.sole.jsonl \
  seek=$R/stage193/data/gpt176.seek.jsonl edit=$R/stage183/data/gpt176.edit.jsonl \
  > $LOGS/decision.txt 2> $LOGS/decision.err || { echo "decide211.py failed: $LOGS/decision.err"; exit 1; }
cat $LOGS/decision.txt
if [ $BYTES = 0 ]; then
  say "run211 done"
else
  say "run211 small done: the first $BYTES bytes of the texts"
fi
