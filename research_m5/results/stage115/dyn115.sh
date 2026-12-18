#!/bin/bash
# Stage 115, named in README before the run: dynamic evaluation of the two kept cells of dev115k.sh.  1) the grid of
# steps on the first half of valid; 2) the step with the lowest mean of the two seeds (decide115b.py choose);
# 3) the whole valid with that step and without learning; 4) decide115b.py judge (logs/dev/decision-dyn.txt).
cd "$(dirname "$0")"
E=${MX_ENWIK8:?set MX_ENWIK8 to the path of enwik8}
K=data/models/enwik8__dev-dm-256-e11-second
grid() {
  log=logs/dev/dyn-grid$2.log
  grep -q "sgd rate 0.3 " "$log" 2>/dev/null && return 0
  : > "$log"
  OMP_NUM_THREADS=2 python3 dyneval115.py --keep "$1" --enwik8 "$E" --half --rule adam --rate 1e-5 3e-5 1e-4 3e-4 1e-3 >> "$log" 2>&1 &&
  OMP_NUM_THREADS=2 python3 dyneval115.py --keep "$1" --enwik8 "$E" --half --rule sgd --rate 0.01 0.03 0.1 0.3 >> "$log" 2>&1
}
full() {
  log=logs/dev/dyn-full$2.log
  OMP_NUM_THREADS=2 python3 dyneval115.py --keep "$1" --enwik8 "$E" --rule "$3" --rate 0 "$4" > "$log" 2>&1
}
grid $K.keep "" & a=$!
grid $K-seed1.keep -seed1 & b=$!
wait $a && wait $b || exit 1
read rule rate < <(python3 decide115b.py choose) || exit 1
full $K.keep "" "$rule" "$rate" & a=$!
full $K-seed1.keep -seed1 "$rule" "$rate" & b=$!
wait $a && wait $b || exit 1
python3 decide115b.py judge | tee logs/dev/decision-dyn.txt
