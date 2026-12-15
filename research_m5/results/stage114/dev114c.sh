#!/bin/bash
# Stage 114, named in README before the run: the second guesses of the memories (--guesses 5) against "lift"
# (--guesses 3, logs/dev/enwik8__dev-dm-256-e11-guesses3.log), and "lift" again with another seed (the spread
# between runs); dm-256, 11 epochs over the 11 pieces, --no-test, side by side (two threads each).
cd "$(dirname "$0")"
E=${MX_ENWIK8:?set MX_ENWIK8 to the path of enwik8}
mkdir -p logs/dev data/models
one() {
  name=enwik8__dev-dm-256-e11-guesses$1$3; log=logs/dev/$name.log
  until grep -q RESULT "$log" 2>/dev/null; do
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python3 rotate114t.py --guesses "$1" --seed "$2" --no-test --enwik8 "$E" \
      --test standard --hidden 256 --epochs 11 --cache data/cache-standard --point "data/models/$name.point" >> "$log" 2>&1 || return 1
  done
}
one 5 0 "" & a=$!
one 3 1 -seed1 & b=$!
wait $a; ra=$?
wait $b; rb=$?
[ $ra -eq 0 ] && [ $rb -eq 0 ]
