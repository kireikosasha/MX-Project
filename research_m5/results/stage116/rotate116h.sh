#!/bin/bash
# Stage 116, named in README before the run: dm-2048 with the slow reader of words (--slow 1 --size 512), taken by
# logs/dev/decision.txt; 33 epochs (the 88 MB three times), --lr 0.0007, on the standard test, as the long runs of
# stage 114.  MX_SEED=N (default 0) repeats it with another seed (logs ...-seedN.log).
cd "$(dirname "$0")"
E=${MX_ENWIK8:?set MX_ENWIK8 to the path of enwik8}
grep -q "^cell: words" logs/dev/decision.txt || { echo "the slow reader is not taken in logs/dev/decision.txt"; exit 1; }
SEED=${MX_SEED:-0}
TAIL=$([ "$SEED" = 0 ] || echo "-seed$SEED")
mkdir -p logs data/models
name=enwik8__rotate116-words-s512-dm-2048-e33$TAIL
log=logs/$name.log
until grep -q RESULT "$log" 2>/dev/null; do
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python3 rotate116.py --slow 1 --size 512 --hidden 2048 --seed "$SEED" \
    --enwik8 "$E" --test standard --lr 0.0007 --epochs 33 --cache ../stage114/data/cache-standard \
    --point "data/models/$name.point" --keep "data/models/$name.keep" >> "$log" 2>&1 || exit 1
done
