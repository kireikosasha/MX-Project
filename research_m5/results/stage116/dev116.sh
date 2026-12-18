#!/bin/bash
# Stage 116, named in README before the run: the slow reader of words (slow116.py) on the cell of the second
# guesses, dm-256, 11 epochs, --no-test, seeds 0 and 1, against the same weights spent two other ways:
#   words  --slow 1 --size 256 --hidden 256  a word LSTM of 256 taking a step at the end of each word
#   bytes  --slow 2 --size 256 --hidden 256  the same LSTM taking a step at every byte (a second layer)
#   wide   --slow 0 --hidden 400             one wider byte LSTM (1 302 098 weights against 1 306 706)
# Two at a time, two threads each; the kept weights go to data/models/*.keep.  Then decide116.py.
cd "$(dirname "$0")"
E=${MX_ENWIK8:?set MX_ENWIK8 to the path of enwik8}
mkdir -p logs/dev data/models
one() {
  case "$1" in
    words) a="--slow 1 --size 256 --hidden 256"; h=256 ;;
    bytes) a="--slow 2 --size 256 --hidden 256"; h=256 ;;
    wide) a="--slow 0 --hidden 400"; h=400 ;;
  esac
  name=enwik8__dev-dm-$h-e11-$1$([ "$2" = 0 ] || echo "-seed$2"); log=logs/dev/$name.log
  until grep -q RESULT "$log" 2>/dev/null; do
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python3 rotate116.py $a --seed "$2" --no-test --enwik8 "$E" --test standard \
      --epochs 11 --cache ../stage114/data/cache-standard --point "data/models/$name.point" \
      --keep "data/models/$name.keep" >> "$log" 2>&1 || return 1
  done
}
(one words 0 && one wide 1 && one bytes 0) & a=$!
(one wide 0 && one words 1 && one bytes 1) & b=$!
wait $a
wait $b
python3 decide116.py | tee logs/dev/decision.txt
