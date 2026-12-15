#!/bin/bash
# Stage 114, named in README before the run: the second seed of the cell with the guesses (--guesses 1) and of the
# second guesses (--guesses 5), so that each of the three cells has two seeds; dm-256, 11 epochs, --no-test,
# side by side (two threads each). decide114d.py picks the cell of the long run from the means of the two seeds.
cd "$(dirname "$0")"
E=${MX_ENWIK8:?set MX_ENWIK8 to the path of enwik8}
mkdir -p logs/dev data/models
one() {
  name=enwik8__dev-dm-256-e11-guesses$1-seed1; log=logs/dev/$name.log
  until grep -q RESULT "$log" 2>/dev/null; do
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python3 rotate114t.py --guesses "$1" --seed 1 --no-test --enwik8 "$E" \
      --test standard --hidden 256 --epochs 11 --cache data/cache-standard --point "data/models/$name.point" >> "$log" 2>&1 || return 1
  done
}
one 1 & a=$!
one 5 & b=$!
wait $a; ra=$?
wait $b; rb=$?
[ $ra -eq 0 ] && [ $rb -eq 0 ]
