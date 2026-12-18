#!/bin/bash
# Stage 118, named in README before the run: a block of experts after the two LSTMs of the cell of stage 116
# (moe118.py), dm-256, 11 epochs, --no-test, seeds 0 and 1:
#   ffn  --many 1 --inner 512  one expert of 512, always working (+262 912 weights, the reading of one expert)
#   moe  --many 8 --inner 512  eight such experts, one working on each byte (+2 105 352 weights, the same reading)
# against the cell of stage 116 without the block (bytes, logs of ../stage116/logs/dev).  Two at a time, two threads
# each; the kept weights go to data/models/*.keep.  Then decide118.py.
cd "$(dirname "$0")"
E=${MX_ENWIK8:?set MX_ENWIK8 to the path of enwik8}
mkdir -p logs/dev data/models
one() {
  case "$1" in
    ffn) a="--many 1 --inner 512" ;;
    moe) a="--many 8 --inner 512" ;;
  esac
  name=enwik8__dev-dm-256-e11-$1$([ "$2" = 0 ] || echo "-seed$2"); log=logs/dev/$name.log
  until grep -q RESULT "$log" 2>/dev/null; do
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python3 rotate118.py $a --size 256 --hidden 256 --seed "$2" --no-test \
      --enwik8 "$E" --test standard --epochs 11 --cache ../stage114/data/cache-standard \
      --point "data/models/$name.point" --keep "data/models/$name.keep" >> "$log" 2>&1 || return 1
  done
}
(one ffn 0 && one moe 1) & a=$!
(one moe 0 && one ffn 1) & b=$!
wait $a
wait $b
python3 decide118.py | tee logs/dev/decision.txt
