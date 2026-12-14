#!/bin/bash
# Stage 114, a choice made before the test is read (named in README before the run): dm-256, 11 epochs over the
# 11 pieces, only the valid text is read (--no-test); the cell without and with the guesses of the memories, side by
# side (two threads each). The memory and the guesses are counted once before (prepare114.py).
cd "$(dirname "$0")"
E=${MX_ENWIK8:?set MX_ENWIK8 to the path of enwik8}
mkdir -p logs/dev data/models
python3 prepare114.py "$E" data/cache-standard standard > logs/dev/prepare.log 2>&1 || exit 1
one() {
  name=enwik8__dev-dm-256-e11-guesses$1; log=logs/dev/$name.log
  until grep -q RESULT "$log" 2>/dev/null; do
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python3 rotate114t.py --guesses "$1" --no-test --enwik8 "$E" --test standard \
      --hidden 256 --epochs 11 --cache data/cache-standard --point "data/models/$name.point" >> "$log" 2>&1 || return 1
  done
}
one 0 & a=$!
one 1 & b=$!
wait $a; ra=$?
wait $b; rb=$?
[ $ra -eq 0 ] && [ $rb -eq 0 ]
