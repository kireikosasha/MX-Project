#!/bin/bash
# Stage 178, the notebook: the device gives its answers by itself -- the third reading of stage 175 -- next to the
# reference that writes its answers by itself (stage 176), from what chain153.sh and triple171.sh have made:
#   what the two readings of the ready device (MX_FIRST, MX_READY) give at the answers of the school texts and of
#   the texts "alone" and "sole" of the triple is collected (stage175/span175.py collect);
#   the third readers are taught, on a graphics card if there is one (stage177/span177.py teach): span goes over
#   the words of the page, look also compares every word with the words of the question, free is look that gets
#   nothing of the first and the second reading (the device without the pointers, stages 177 and 179), and on a
#   card four bigger ones: big is look with 256 units in two layers, wide is big that gets 256 numbers of a word and
#   not 64, long is wide taught three times as long, longfree is long that gets nothing of the two readings; the
#   epoch of each is chosen by the dev half of the questions that stand alone;
#   the readers give their answers (span177.py read); GPT-2 small of the triple (gpt162.pt) writes its answers by
#   itself (stage176/gen176.py); decide178.py scores both sides by the rules of SQuAD and prints the rules of the
#   stages 175 and 176 in their words.
# The variables of triple171.sh (MX_WORK, MX_SQUAD, MX_FIRST, MX_READY, MX_JUDGE, MX_JUDGE_FIRST, MX_CORES, MX_QUICK,
# MX_DEVICE, MX_GPT, MX_GPT_PYTHON, MX_REFERENCE), and: MX_SPAN_EPOCHS (default 5), MX_READERS (default: span look
# free, and big wide long longfree on a card).  The judge is asked only when it stands on the first reading of the
# device (MX_JUDGE_FIRST is MX_FIRST).  In a trial (MX_QUICK=1) a reader sees 20 blocks in one epoch, only the dev
# half is answered and the reference writes 40 answers.  If the card fails a reader, the reader is taught on the
# processor.  A step that is done is not done again.
SQUAD=${MX_SQUAD:?the folder with train-v1.1.json and dev-v1.1.json}
W=${MX_WORK:?the folder everything is kept in}
FIRST=${MX_FIRST:?the first reading of the ready device}
READY=${MX_READY:?the ready second reader on top of MX_FIRST}
CORES=${MX_CORES:-2}
QUICK=${MX_QUICK:-0}
DEVICE=${MX_DEVICE:-auto}
GPT=${MX_GPT:-gpt2}
GPTPY=${MX_GPT_PYTHON:-python3}
REFERENCE=${MX_REFERENCE:-1}
JUDGE=${MX_JUDGE:-}
JUDGE_FIRST=${MX_JUDGE_FIRST:-}
EPOCHS=${MX_SPAN_EPOCHS:-5}
case "$W$SQUAD$FIRST$READY$JUDGE$JUDGE_FIRST" in *" "*) echo "a path has a space in it"; exit 1;; esac
cd "$(dirname "$0")" || exit 1
R=..
T=$W/triple
D=$W/span
L=$D/logs
COUNTS=$W/word-counts.npz
NAME=$(basename "$READY" .pt)
for f in "$SQUAD/dev-v1.1.json" "$FIRST" "$READY" "$COUNTS" "$W/school/school-probes.jsonl" \
         "$T/alone8" "$T/alone-probes.jsonl" "$T/ll/$NAME.alone.npy"; do
  [ -s "$f" ] || { echo "$f is not there (chain153.sh and triple171.sh first)"; exit 1; }
done
for d in "$W/states/squad-school" "$T/states/alone"; do
  [ -e "$d/done" ] || { echo "the states of the cell are not kept in $d (chain153.sh and triple171.sh first)"; exit 1; }
done
mkdir -p "$L" "$D/probes" "$D/cache" "$D/heads" "$D/answers" || exit 1
say() { echo "$(date -u +%H:%M:%S) $*"; }
free_gb() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }

# the answers people gave to the questions of the dev set
grep -q "^gold175: " "$L/gold.log" 2>/dev/null && [ -s "$D/gold.json" ] || python3 -I $R/stage175/gold175.py \
  --dev "$SQUAD/dev-v1.1.json" --out "$D/gold.json" > "$L/gold.log" 2>&1 || { echo "gold175.py failed: $L/gold.log"; exit 1; }

# the texts: the school texts (their taught parts) and the texts of the triple
SCHOOLS=""
taught() {  # taught N PROBES: the answers of the taught part of a school text
  [ -s "$D/probes/school-$1.jsonl" ] && return 0
  python3 -I -c 'import json, os, sys
with open(sys.argv[1]) as fh, open(sys.argv[2] + ".new", "w") as out:
    for line in fh:
        if json.loads(line)["split"] == "test":
            out.write(line)
os.replace(sys.argv[2] + ".new", sys.argv[2])' "$2" "$D/probes/school-$1.jsonl"
}
taught 1 "$W/school/school-probes.jsonl" || { echo "the probes of the school text 1 failed"; exit 1; }
SCHOOLS="school-1"
for s in "$W"/states/school-[2-9]; do
  [ -e "$s/done" ] || continue
  n=${s##*-}
  [ -s "$W/school/school-probes-$n.jsonl" ] || continue
  taught "$n" "$W/school/school-probes-$n.jsonl" || { echo "the probes of the school text $n failed"; exit 1; }
  SCHOOLS="$SCHOOLS school-$n"
done
states_of() {  # states_of TEXT: the folder of its kept states
  case "$1" in
    school-1) echo "$W/states/squad-school";;
    school-*) echo "$W/states/$1";;
    *) echo "$T/states/$1";;
  esac
}
probes_of() {  # probes_of TEXT
  case "$1" in
    school-*) echo "$D/probes/$1.jsonl";;
    *) echo "$T/$1-probes.jsonl";;
  esac
}
DEEDS=alone
if [ -e "$T/states/sole/done" ] && [ -s "$T/sole-probes.jsonl" ] && [ -s "$T/ll/$NAME.sole.npy" ]; then
  DEEDS="alone sole"
else
  say "the page a search found first is not read by the triple: only the questions alone are answered"
fi
WHO=""
if [ -n "$JUDGE" ] && [ "$JUDGE_FIRST" = "$FIRST" ] && [ -s "$JUDGE" ]; then
  WHO="--judge $JUDGE"
elif [ -n "$JUDGE" ]; then
  say "the judge stands on another first reading: it is not asked"
fi

# what the two readings give at the answers, as many texts at a time as the cores and the memory let (at most three)
collect() {  # collect TEXT [--judge J]
  local name=$1
  shift
  grep -q "SPAN175 collect " "$L/collect-$name.log" 2>/dev/null && [ -s "$D/cache/$name.npz" ] && return 0
  OMP_NUM_THREADS=1 python3 $R/stage175/span175.py collect --first "$FIRST" --again "$READY" --counts "$COUNTS" \
    --states "$(states_of "$name")" --probes "$(probes_of "$name")" --out "$D/cache/$name.npz" "$@" \
    > "$L/collect-$name.log" 2>&1
}
AT=$CORES
[ "$AT" -gt 3 ] && AT=3
FREE=$(free_gb)
[ "$AT" -gt $((FREE / 4)) ] && AT=$((FREE / 4))
[ "$AT" -lt 1 ] && AT=1
PIDS=""
i=0
for name in $SCHOOLS $DEEDS; do
  case "$name" in
    school-*) collect "$name" & ;;
    *) collect "$name" $WHO & ;;
  esac
  PIDS="$PIDS $!"
  i=$((i + 1))
  if [ $((i % AT)) = 0 ]; then
    wait $PIDS
    PIDS=""
  fi
done
[ -n "$PIDS" ] && wait $PIDS
for name in $SCHOOLS $DEEDS; do
  grep -q "SPAN175 collect " "$L/collect-$name.log" && [ -s "$D/cache/$name.npz" ] \
    || { echo "collect failed: $L/collect-$name.log"; exit 1; }
  say "$(grep "SPAN175 collect " "$L/collect-$name.log" | cut -c1-230)"
done

# the third readers
CARD=0
case "$DEVICE" in
  auto) python3 -c 'import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)' 2>/dev/null && CARD=1;;
  cuda*) CARD=1;;
esac
if [ "$DEVICE" = auto ]; then
  [ "$CARD" = 1 ] && DEVICE=cuda || DEVICE=cpu
fi
if [ -n "${MX_READERS:-}" ]; then
  READERS=$MX_READERS
elif [ "$CARD" = 1 ]; then
  READERS="span look free big wide long longfree"
else
  READERS="span look free"
fi
STATES=""
CACHES=""
for name in $SCHOOLS; do
  STATES="$STATES $(states_of "$name")"
  CACHES="$CACHES $D/cache/$name.npz"
done
TRIAL=""
PART=""
if [ "$QUICK" = 1 ]; then
  TRIAL="--blocks 20"
  EPOCHS=1
  PART="--part dev"
fi
teach() {  # teach NAME: a reader by its name
  local name=$1 shape tables=same device=$DEVICE epochs=$EPOCHS
  case "$name" in
    span) shape="";;
    look) shape="--attend 24";;
    free) shape="--attend 24 --blind";;
    big) shape="--attend 24 --hidden 256 --layers 2";;
    wide) shape="--attend 24 --hidden 256 --layers 2 --kd 256";;
    long) shape="--attend 24 --hidden 256 --layers 2 --kd 256"; epochs=$((EPOCHS * 3));;
    longfree) shape="--attend 24 --hidden 256 --layers 2 --kd 256 --blind"; epochs=$((EPOCHS * 3));;
    *) echo "MX_READERS: span, look, free, big, wide, long, longfree"; return 1;;
  esac
  grep -q "SPAN177 teach done" "$L/teach-$name.log" 2>/dev/null && [ -s "$D/heads/$name.pt" ] && return 0
  while :; do
    OMP_NUM_THREADS=$CORES python3 $R/stage177/span177.py teach --counts "$COUNTS" --school $STATES \
      --school-cache $CACHES --dev "$T/states/alone" --dev-cache "$D/cache/alone.npz" --gold "$D/gold.json" \
      --epochs "$epochs" $TRIAL --device "$device" --tables "$tables" --out "$D/heads/$name.pt" $shape \
      > "$L/teach-$name.log" 2>&1
    grep -q "SPAN177 teach done" "$L/teach-$name.log" && [ -s "$D/heads/$name.pt" ] && return 0
    [ "$device" = cpu ] && return 1
    if [ "$tables" = same ] && grep -qi "out of memory" "$L/teach-$name.log"; then
      # the card is too small for the states of all the texts: they stay in the memory of the machine
      say "$name: the card is out of memory, the states of the cell are kept in the memory of the machine"
      tables=cpu
    else
      say "$name: the card failed ($(tail -n 1 "$L/teach-$name.log" | cut -c1-120)), the reader is taught on the processor"
      cp "$L/teach-$name.log" "$L/teach-$name.card.log"
      device=cpu
      tables=same
    fi
  done
}
for name in $READERS; do
  teach "$name" || { echo "the teaching failed: $L/teach-$name.log"; exit 1; }
  say "$name: $(grep "teach done" "$L/teach-$name.log" | cut -c1-150)"
done

# the answers of the readers
answer() {  # answer READER TEXT
  local device
  grep -q "SPAN177 .* reads " "$L/read-$1-$2.log" 2>/dev/null && [ -s "$D/answers/$1.$2.jsonl" ] && return 0
  for device in "$DEVICE" cpu; do
    OMP_NUM_THREADS=$CORES python3 $R/stage177/span177.py read --span "$D/heads/$1.pt" --counts "$COUNTS" \
      --states "$T/states/$2" --cache "$D/cache/$2.npz" --device "$device" --out "$D/answers/$1.$2.jsonl" $PART \
      > "$L/read-$1-$2.log" 2>&1
    grep -q "SPAN177 .* reads " "$L/read-$1-$2.log" && return 0
    [ "$device" = cpu ] && return 1
    say "$1 on $2: the card failed the reading, it goes on the processor"
  done
  return 1
}
for name in $READERS; do
  for text in $DEEDS; do
    answer "$name" "$text" || { echo "the reading failed: $L/read-$name-$text.log"; exit 1; }
  done
done
say "the readers have given their answers:$(for name in $READERS; do printf ' %s' "$name"; done)"

# the reference writes its answers by itself
REF=""
if [ "$REFERENCE" = 1 ] && [ -s "$T/gpt162.pt" ] && "$GPTPY" -c "import transformers" 2>/dev/null; then
  READS=""
  for text in $DEEDS; do
    READS="$READS --read $text $T/${text}8 $T/$text-probes.jsonl"
  done
  HALF="--part test"
  [ "$QUICK" = 1 ] && HALF="--part dev --first 40"
  DONE=1
  for text in $DEEDS; do
    [ -s "$D/gpt176.$text.jsonl" ] || DONE=0
  done
  if [ "$DONE" = 0 ]; then
    OMP_NUM_THREADS=$CORES "$GPTPY" $R/stage176/gen176.py --model "$GPT" --weights "$T/gpt162.pt" --out "$D" \
      --device "$DEVICE" $HALF $READS > "$L/gen176.log" 2>&1
    grep -q "GEN176 done" "$L/gen176.log" || { echo "gen176.py failed: $L/gen176.log"; exit 1; }
  fi
  REF="--reference $D"
  say "the reference has written: $(grep "answers written" "$L/gen176.log" | cut -c1-150 | tr '\n' ' ')"
else
  say "the reference does not write (MX_REFERENCE=0, no transformers or no weights of the triple)"
fi

SOLE=""
case " $DEEDS " in *" sole "*) SOLE="--sole $T/sole-probes.jsonl $T/ll/$NAME.sole.npy";; esac
TRIAL=""
[ "$QUICK" = 1 ] && TRIAL="--part dev"
python3 decide178.py --data "$D" --gold "$D/gold.json" --readers $READERS \
  --alone "$T/alone-probes.jsonl" "$T/ll/$NAME.alone.npy" $SOLE $REF $TRIAL \
  || { echo "decide178.py failed"; exit 1; }
say "span178 done"
