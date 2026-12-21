#!/bin/bash
# Stage 123: the foreign memory, five orders one after another (two at once ran out of memory).
E8=${MX_ENWIK8:?}
E9=${MX_ENWIK9:?}
cd "$(dirname "$0")"
for k in 32 24 16 12 8; do
  [ -f data/cache-foreign/order-$k.top2.npy ] && continue
  OMP_NUM_THREADS=4 python3 build123.py --enwik8 $E8 --enwik9 $E9 --order $k --out data/cache-foreign > logs/build-$k.log 2>&1 || exit 1
done
echo "build123 done"
