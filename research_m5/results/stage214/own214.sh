#!/bin/bash
# Stage 214: the device with no net answers questions on pages of one's own.  The pages and the questions are a JSON
# file (stage189/text189.py says how it is written).  No net reads the page: every word gets its vector from a
# dictionary counted from the library (stage201/kind201.py vectors: the pairs of neighbour words, a decomposition,
# nothing is taught), the look of the word and its letters (stage208/enc208.py); the reader gives a run of words of
# the page for every question.  Nothing is taught here: the reader is a file of the repository.
#
#   MX_ENWIK8      the path of enwik8 (the pages are laid into its test part; its first 90 MB give the word counts)
#   MX_PAGES       the JSON file of pages and questions
#   MX_WORK        a folder for the work; every file of pages gets its own folder there, the dictionary is kept once
#   MX_LIBRARY     the megabytes of the library the dictionary is counted on: 900 (default; the reader words of
#                  stage 208, colab/readers/words.pt) or 90 (the reader w090 of stage 212, colab/readers/w090.pt,
#                  when it is in the repository); a reader reads only over the dictionary it was taught with
#   MX_ENWIK9      the path of enwik9: asked for only with MX_LIBRARY=900 and only while the dictionary is not counted
#   MX_VECTORS     a dictionary that is counted already (a file of kind201.py vectors of the same library)
#   MX_READER      the reader (default: by MX_LIBRARY)
#   MX_CORES       the threads (default 2)
#
# The answers are printed and stay in WORK/KEY/answers.txt; a second run on the same pages only prints them.
E8=${MX_ENWIK8:?the path of enwik8}
PAGES=${MX_PAGES:?the JSON file of pages and questions}
WORK=${MX_WORK:?a folder for the work}
LIB=${MX_LIBRARY:-900}
CORES=${MX_CORES:-2}
mkdir -p "$WORK" || exit 1
E8=$(readlink -f "$E8"); PAGES=$(readlink -f "$PAGES"); WORK=$(readlink -f "$WORK")
E9=${MX_ENWIK9:+$(readlink -f "$MX_ENWIK9")}
VECTORS=${MX_VECTORS:+$(readlink -f "$MX_VECTORS")}
READER=${MX_READER:+$(readlink -f "$MX_READER")}
cd "$(dirname "$0")" || exit 1
R=$(readlink -f ..)
M5=$R/..
case "$LIB" in
  900) SOURCE=$E9; READER=${READER:-$M5/colab/readers/words.pt};;
  90) SOURCE=$E8; READER=${READER:-$M5/colab/readers/w090.pt};;
  *) echo "MX_LIBRARY is 900 or 90"; exit 1;;
esac
[ -s "$READER" ] || { echo "no reader for the dictionary of $LIB MB: $READER is not there"; exit 1; }
for f in "$E8" "$PAGES"; do
  [ -s "$f" ] || { echo "$f is not there"; exit 1; }
done
VECTORS=${VECTORS:-$WORK/vectors/counted-$(printf %05d "$LIB").npz}
COUNTS=$WORK/word-counts.npz
say() { echo "$(date -u +%H:%M:%S) $*"; }

# the dictionary: once for a folder of work
if ! [ -s "$VECTORS" ]; then
  [ -s "$SOURCE" ] || { echo "the dictionary of $LIB MB is not counted and MX_ENWIK9 is not there"; exit 1; }
  mkdir -p "$WORK/vectors" || exit 1
  say "the dictionary is counted from the first $LIB MB of the library (once; 900 MB take about twelve minutes)"
  OMP_NUM_THREADS=$CORES python3 "$R/stage201/kind201.py" vectors --text "$SOURCE" --sizes "$LIB" --chunk 90 \
    --out "$WORK/vectors.part" > "$WORK/vectors-$LIB.log" 2>&1 \
    && grep -q "KIND201 vectors: .* get a vector" "$WORK/vectors-$LIB.log" \
    && mv "$WORK/vectors.part/counted-$(printf %05d "$LIB").npz" "$VECTORS" \
    || { echo "the dictionary failed: $WORK/vectors-$LIB.log"; tail -n 3 "$WORK/vectors-$LIB.log"; exit 1; }
  say "the dictionary: $(grep "KIND201 vectors: .* get a vector" "$WORK/vectors-$LIB.log" \
    | sed 's/.*KIND201 vectors: //' | cut -c1-150)"
fi

# the word counts of the taught part of enwik8: what the search of the words of a question takes; once as well
[ -s "$COUNTS" ] || python3 "$R/stage146/point146.py" counts --enwik8 "$E8" --out "$COUNTS" \
  > "$WORK/counts.log" 2>&1 \
  || { echo "the word counts failed: $WORK/counts.log"; exit 1; }

T0=$(date +%s)
KEY=$(cat "$PAGES" "$READER" | sha256sum | cut -c1-12)-$LIB
W=$WORK/$KEY
L=$W/logs
mkdir -p "$L" || exit 1
if grep -q "^OWN189: " "$W/answers.txt" 2>/dev/null; then
  cat "$W/answers.txt"
  say "own214: these pages were answered before: $W/answers.txt"
  exit 0
fi

# the text: every question alone under its page
if ! grep -q "^own8: " "$L/text189.log" 2>/dev/null || ! [ -s "$W/own8" ]; then
  python3 -I "$R/stage189/text189.py" --pages "$PAGES" --enwik8 "$E8" --out "$W" > "$L/text189.log" 2>&1 \
    || { echo "text189.py failed: $L/text189.log"; tail -n 3 "$L/text189.log"; exit 1; }
fi
say "$(grep "^own8: " "$L/text189.log" | cut -c1-210)"

# the states of the words of the pages: no net, the dictionary and the look of a word
if ! [ -e "$W/states/done" ]; then
  MX_RESULTS=$R OMP_NUM_THREADS=$CORES python3 "$R/stage208/enc208.py" states --kind words --vectors "$VECTORS" \
    --text "$W/own8" --out "$W/states" > "$L/states.log" 2>&1
  [ -e "$W/states/done" ] || { echo "enc208.py failed: $L/states.log"; tail -n 3 "$L/states.log"; exit 1; }
fi
say "no net has read the pages: $(grep "ENC208 " "$L/states.log" | sed 's/.*ENC208 //' | cut -c1-200)"

# what the reader takes of the text, and the answers
grep -q "FREE186 collect " "$L/collect.log" 2>/dev/null && [ -s "$W/own.npz" ] || \
  OMP_NUM_THREADS=1 python3 "$R/stage186/free186.py" collect --prefix --relative --counts "$COUNTS" \
    --states "$W/states" --probes "$W/own-probes.jsonl" --out "$W/own.npz" > "$L/collect.log" 2>&1
grep -q "FREE186 collect " "$L/collect.log" && [ -s "$W/own.npz" ] \
  || { echo "free186.py collect failed: $L/collect.log"; exit 1; }
grep -q "SPAN177 .* reads " "$L/read.log" 2>/dev/null && [ -s "$W/answers.jsonl" ] || \
  OMP_NUM_THREADS=$CORES python3 "$R/stage177/span177.py" read --span "$READER" --counts "$COUNTS" \
    --states "$W/states" --cache "$W/own.npz" --device cpu --out "$W/answers.jsonl" > "$L/read.log" 2>&1
grep -q "SPAN177 .* reads " "$L/read.log" && [ -s "$W/answers.jsonl" ] \
  || { echo "the reading failed: $L/read.log"; tail -n 3 "$L/read.log"; exit 1; }
python3 "$R/stage189/show189.py" --asked "$W/own-asked.json" --answers "$W/answers.jsonl" > "$W/answers.txt.new" \
  2> "$L/show.err" || { echo "show189.py failed: $L/show.err"; exit 1; }
mv "$W/answers.txt.new" "$W/answers.txt"
# the states and the text of the pages are not needed any more: a hundred megabytes for every file of pages
python3 -c 'import os, shutil, sys
w = os.path.abspath(sys.argv[1])
assert w.startswith(os.path.abspath(sys.argv[2]) + os.sep), w
shutil.rmtree(os.path.join(w, "states"), ignore_errors=True)
for name in ("own8", "own.npz"):
    if os.path.exists(os.path.join(w, name)):
        os.remove(os.path.join(w, name))' "$W" "$WORK"
cat "$W/answers.txt"
say "own214 done: the pages took $(( $(date +%s) - T0 )) seconds (the dictionary and the word counts: once)"
say "own214: $W/answers.txt"
