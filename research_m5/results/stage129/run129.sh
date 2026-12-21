#!/bin/bash
# Stage 129 (named in README before the runs): the narrow readers of stage 125 with the encyclopedia on the standard
# test.  dm-128 and then dm-64 (the byte LSTM and the second LSTM at every byte, both of that width), each with the
# foreign memory of stage 123, read the 88 MB three times (33 epochs, seed 0, as stage 124) and are read once on the
# test (rotate124.py, unchanged); then the rules (decide129.py).  One run at a time (a run with the foreign memory needs
# 8-12 GB).  One epoch per run of the script, so a restart goes on from the last epoch.
E8=${MX_ENWIK8:?set MX_ENWIK8 to the path of enwik8}
cd "$(dirname "$0")"
mkdir -p logs data/models
S124=../stage124
for h in 128 64; do
  name=enwik8__rotate124-foreign-s$h-depth2-dm-$h-e33
  until grep -q RESULT "logs/$name.log" 2>/dev/null; do
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python3 $S124/rotate124.py --depth 2 --size $h --hidden $h --seed 0 \
      --enwik8 "$E8" --test standard --epochs 33 --cache ../stage114/data/cache-standard \
      --foreign ../stage123/data/cache-foreign --mask ../stage123/data/valid-copies.npy \
      --test-mask $S124/data/test-copies.npy --point "data/models/$name.point" --keep "data/models/$name.keep" \
      >> "logs/$name.log" 2>&1 || exit 1
  done
done
python3 decide129.py | tee logs/decision.txt
