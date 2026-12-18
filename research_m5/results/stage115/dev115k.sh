#!/bin/bash
# Stage 115, named in README before the run: the cell of the second guesses (rotate115.py --attend 0), dm-256,
# 11 epochs, --no-test, seeds 0 and 1 side by side (two threads each), with the kept weights written to
# data/models/*.keep for the dynamic evaluation (dyneval115.py).
cd "$(dirname "$0")"
E=${MX_ENWIK8:?set MX_ENWIK8 to the path of enwik8}
mkdir -p logs/dev data/models
one() {
  name=enwik8__dev-dm-256-e11-second$([ "$1" = 0 ] || echo "-seed$1"); log=logs/dev/$name.log
  until grep -q RESULT "$log" 2>/dev/null; do
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python3 rotate115.py --attend 0 --seed "$1" --no-test --enwik8 "$E" \
      --test standard --hidden 256 --epochs 11 --cache ../stage114/data/cache-standard \
      --point "data/models/$name.point" --keep "data/models/$name.keep" >> "$log" 2>&1 || return 1
  done
}
one 0 & a=$!
one 1 & b=$!
wait $a; ra=$?
wait $b; rb=$?
[ $ra -eq 0 ] && [ $rb -eq 0 ]
