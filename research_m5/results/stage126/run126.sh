#!/bin/bash
# Stage 126: the search probe on the kept cells of stages 116 (bytes) and 123 (with the foreign memory), two seeds each.
E8=${MX_ENWIK8:?}
E9=${MX_ENWIK9:?}
cd "$(dirname "$0")"
mkdir -p logs
grep -q "search126 done" logs/search126.log 2>/dev/null && exit 0
M116=../stage116/data/models
M123=../stage123/data/models
OMP_NUM_THREADS=4 python3 search126.py --enwik8 $E8 --enwik9 $E9 --mask ../stage123/data/valid-copies.npy \
  --bytes $M116/enwik8__dev-dm-256-e11-bytes.keep $M116/enwik8__dev-dm-256-e11-bytes-seed1.keep \
  --foreign $M123/enwik8__dev-dm-256-e11-foreign.keep $M123/enwik8__dev-dm-256-e11-foreign-seed1.keep \
  > logs/search126.log 2>&1
