#!/bin/bash
# Stage 120, named in README before the run: is the depth of the reader in its weights or in its reading?
# deep120.py, dm-256, 11 epochs, --no-test, seeds 0 and 1:
#   deep   --depth 3          a third LSTM of 256 at every byte with its own weights (+592 128 weights)
#   twice  --depth 3 --share  the second LSTM read twice over each byte (the reading of deep, the weights of bytes)
# against the cell of stage 116 (bytes, --depth 2, logs of ../stage116/logs/dev).  Two at a time, two threads each;
# the kept weights go to data/models/*.keep.  Then decide120.py.
cd "$(dirname "$0")"
E=${MX_ENWIK8:?set MX_ENWIK8 to the path of enwik8}
mkdir -p logs/dev data/models
one() {
  case "$1" in
    deep) a="--depth 3" ;;
    twice) a="--depth 3 --share" ;;
  esac
  name=enwik8__dev-dm-256-e11-$1$([ "$2" = 0 ] || echo "-seed$2"); log=logs/dev/$name.log
  until grep -q RESULT "$log" 2>/dev/null; do
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python3 rotate120.py $a --size 256 --hidden 256 --seed "$2" --no-test \
      --enwik8 "$E" --test standard --epochs 11 --cache ../stage114/data/cache-standard \
      --point "data/models/$name.point" --keep "data/models/$name.keep" >> "$log" 2>&1 || return 1
  done
}
(one deep 0 && one twice 1) & a=$!
(one twice 0 && one deep 1) & b=$!
wait $a
wait $b
python3 decide120.py | tee logs/dev/decision.txt
