#!/bin/bash
# Stage 143: the pointer of stage 141 on top of the cell that reads with the library of 8.12 GB.  Nothing is taught.
#   MX_ENWIK8=/path/to/enwik8 bash run143.sh
# Needs the memory of enwik8 (../stage114/data/cache-standard), the big foreign tables of enwik8
# (../stage131/data/cache-foreign-big), the pointer of stage 141 (../stage141/data/pointer.pt) and, if it is there,
# the pointer of the school (../stage142/data/pointer.pt).
E8=${MX_ENWIK8:?set MX_ENWIK8 to the path of enwik8}
cd "$(dirname "$0")" || exit 1
mkdir -p data logs
KEEP=../stage124/data/models/enwik8__rotate124-foreign-s256-depth2-dm-256-e33.keep
MEM=../stage114/data/cache-standard
BIG=../stage131/data/cache-foreign-big
export OMP_NUM_THREADS=4

reading() {  # reading LOG HEAD OUT SPLIT: done once
  grep -q "POINT141 .* reads " "$1" 2>/dev/null && return 0
  python3 ../stage141/point141.py read --keep $KEEP --head "$2" --text "$E8" --split "$4" --cache $MEM \
    --foreign $BIG --out "$3" > "$1" 2>&1
}

reading logs/read143-test.log ../stage141/data/pointer.pt data/ll test || exit 1
reading logs/read143-valid.log ../stage141/data/pointer.pt data/ll valid || exit 1
if [ -e ../stage142/data/pointer.pt ]; then
  reading logs/read143-test-school.log ../stage142/data/pointer.pt data/ll-school test || exit 1
fi
python3 decide143.py | tee logs/decision.txt
