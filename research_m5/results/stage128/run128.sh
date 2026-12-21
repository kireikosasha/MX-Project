#!/bin/bash
# Stage 128: the probe of the foreign memory of words and of short contexts (probe128.py), over the kept cells of
# stage 123 (with the encyclopedia) and of stage 116 (without it), seeds 0 and 1.
E8=${MX_ENWIK8:?}
E9=${MX_ENWIK9:?}
cd "$(dirname "$0")"
mkdir -p logs
grep -q "probe128 done" logs/probe128.log 2>/dev/null && exit 0
OMP_NUM_THREADS=4 python3 probe128.py --enwik8 $E8 --enwik9 $E9 --mask ../stage123/data/valid-copies.npy \
  --bytes ../stage116/data/models/enwik8__dev-dm-256-e11-bytes.keep ../stage116/data/models/enwik8__dev-dm-256-e11-bytes-seed1.keep \
  --foreign ../stage123/data/models/enwik8__dev-dm-256-e11-foreign.keep ../stage123/data/models/enwik8__dev-dm-256-e11-foreign-seed1.keep \
  > logs/probe128.log 2>&1
