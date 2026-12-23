#!/bin/bash
# The two trials of the window after stage 147 (their bars and outcomes are in README): three pointers of the form of
# seek-squad (stage 146) with more numbers in the search -- the shape of a word (s), the shape and the sentence (ss),
# counted vectors of words (v) -- taught in the school of real questions at once.  Only the dev half is read.
#   bash run.sh /path/to/enwik8
cd "$(dirname "$0")" || exit 1
E8=${1:?the path of enwik8}
A=../stage145
P=../stage146
mkdir -p data/heads logs
ulimit -v 18500000
[ -s data/vectors.npz ] || python3 vectors.py make --text "$E8" --size 90000000 --dim 64 --svd 4 \
  --out data/vectors.npz > logs/vectors.log 2>&1 || exit 1
python3 vectors.py near --vectors data/vectors.npz --text "$E8" invented wife river 1983 yards luther who when many \
  built president german three october king broncos london physicist > logs/near.txt 2>&1
run() {  # run NAME THREADS FLAGS...
  local name=$1 threads=$2
  shift 2
  OMP_NUM_THREADS=$threads python3 point151.py "$@" teach --counts $P/data/word-counts.npz \
    --like ../stage144/data/heads/prev4-wide.pt --search --start 3 --prefix --relative \
    --plain ../stage144/data/states/plain --school $A/data/states/squad-school \
    --dev $A/data/states/squad-valid --probes $A/data/school-probes.jsonl \
    --head data/heads/$name.pt > logs/teach-$name.log 2>&1 &
}
run s 1 --shape
run ss 1 --shape --sentence
run v 2 --vectors data/vectors.npz
wait
python3 look151.py --shape data/heads/s.pt > logs/look-s.txt
python3 look151.py --shape --sentence data/heads/ss.pt > logs/look-ss.txt
python3 look151.py --vectors data/vectors.npz data/heads/v.pt > logs/look-v.txt
cat logs/look-*.txt
