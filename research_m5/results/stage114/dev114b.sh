#!/bin/bash
# Stage 114, two more changes of the cell chosen on the valid text only (named in README before the run): dm-256,
# 11 epochs over the 11 pieces, --no-test; "ahead" (--guesses 2) and "lift" (--guesses 3) side by side (two threads
# each), each against the cell with the guesses on the same check (logs/dev/enwik8__dev-dm-256-e11-guesses1.log).
# With MX_BOTH=1 it runs their sum (--guesses 4) alone.
cd "$(dirname "$0")"
E=${MX_ENWIK8:?set MX_ENWIK8 to the path of enwik8}
mkdir -p logs/dev data/models
one() {
  name=enwik8__dev-dm-256-e11-guesses$1; log=logs/dev/$name.log
  until grep -q RESULT "$log" 2>/dev/null; do
    OMP_NUM_THREADS=$2 MKL_NUM_THREADS=$2 python3 rotate114t.py --guesses "$1" --no-test --enwik8 "$E" --test standard \
      --hidden 256 --epochs 11 --cache data/cache-standard --point "data/models/$name.point" >> "$log" 2>&1 || return 1
  done
}
if [ -n "$MX_BOTH" ]; then
  one 4 4
  exit $?
fi
one 2 2 & a=$!
one 3 2 & b=$!
wait $a; ra=$?
wait $b; rb=$?
[ $ra -eq 0 ] && [ $rb -eq 0 ]
