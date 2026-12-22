#!/bin/bash
# Stage 138: the same foreign text in another order (order138.py): the pages a search finds first, pages at random,
# the youngest pages; 90, 270 and 900 MB of each are counted and read by the cells of stages 124, 123 and 125.
cd "$(dirname "$0")" || exit 1
E8=${MX_ENWIK8:?the path of enwik8}
E9=${MX_ENWIK9:?the path of enwik9}
MORE=${MX_MORE:?the path of the cleaned new pages of stage 131}
export OMP_NUM_THREADS=1
mkdir -p logs/parts data
if ! grep -q "order138 select done" logs/select.log 2>/dev/null; then
  python3 order138.py select --enwik8 "$E8" --enwik9 "$E9" --more "$MORE" --copies ../stage131/data \
    --out data/order > logs/select.log 2>&1 || exit 1
fi
tables() {  # tables NAME SIZES...: the tables of a list, one process for each order
  local name=$1
  shift
  [ -e data/tables/$name/done ] && return 0
  for k in 8 12 16 24 32; do
    python3 order138.py count --enwik8 "$E8" --enwik9 "$E9" --more "$MORE" --list data/order/$name.npz \
      --out data/tables/$name --sizes "$@" --orders $k > logs/count-$name-$k.log 2>&1 &
  done
  wait
  for k in 8 12 16 24 32; do grep -q "order138 count done" logs/count-$name-$k.log || return 1; done
  touch data/tables/$name/done
}
tables oldest 90 || exit 1
tables search 90 270 900 || exit 1
tables random 90 270 900 || exit 1
tables youngest 900 || exit 1
one() {  # one NAME FOLDER: the standard test, then valid, with the masks of order138.py
  local name=$1 dir=$2
  grep -q SWAP133 logs/parts/$name-test.log 2>/dev/null || python3 ../stage133/swap133.py --enwik8 "$E8" \
    --split test --mask data/order/test-mask.npy --foreign $dir \
    --keep ../stage124/data/models/enwik8__rotate124-foreign-s256-depth2-dm-256-e33.keep \
    > logs/parts/$name-test.log 2>&1 || return 1
  [ "$(grep -c SWAP133 logs/parts/$name-valid.log 2>/dev/null)" = 2 ] || python3 ../stage133/swap133.py \
    --enwik8 "$E8" --split valid --mask data/order/valid-mask.npy --foreign $dir \
    --keep ../stage123/data/models/enwik8__dev-dm-256-e11-foreign.keep \
    ../stage125/data/models/enwik8__dev-dm-64-e11-foreign.keep > logs/parts/$name-valid.log 2>&1 || return 1
}
JOBS=("all ../stage131/data/cache-foreign-big" "oldest-size-00900 ../stage123/data/cache-foreign")
for name in oldest search random youngest; do
  for d in data/tables/$name/size-*; do JOBS+=("$name-$(basename $d) $d"); done
done
for j in 0 1 2; do
  ( i=$j; while [ $i -lt ${#JOBS[@]} ]; do one ${JOBS[$i]} || exit 1; i=$((i + 3)); done ) &
done
wait
python3 decide138.py | tee logs/decision.txt
