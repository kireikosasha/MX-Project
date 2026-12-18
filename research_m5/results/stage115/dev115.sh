#!/bin/bash
# Stage 115, named in README before the run: the cell of second114.py with one head of attention over the reader's
# own past (attend115.py: span 256, width 64), dm-256, 11 epochs, --no-test, seeds 0 and 1 side by side (two
# threads each).  decide115.py compares the mean of the two seeds with that of the second guesses without
# attention (stage 114, logs/dev/...guesses5[-seed1].log).
cd "$(dirname "$0")"
E=${MX_ENWIK8:?set MX_ENWIK8 to the path of enwik8}
mkdir -p logs/dev data/models
one() {
  name=enwik8__dev-dm-256-e11-attend$([ "$1" = 0 ] || echo "-seed$1"); log=logs/dev/$name.log
  until grep -q RESULT "$log" 2>/dev/null; do
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python3 rotate115.py --attend 1 --seed "$1" --no-test --enwik8 "$E" \
      --test standard --hidden 256 --epochs 11 --cache ../stage114/data/cache-standard \
      --point "data/models/$name.point" >> "$log" 2>&1 || return 1
  done
}
one 0 & a=$!
one 1 & b=$!
wait $a; ra=$?
wait $b; rb=$?
[ $ra -eq 0 ] && [ $rb -eq 0 ]
