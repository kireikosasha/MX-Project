#!/bin/bash
# Stage 139 (named in README before the run): questions about facts.  The text of the questions (text139.py), the
# features of its valid and test bytes from the memory of enwik8 already counted (prepare139.py), the tables of the
# library for the contexts it asks, at 90 MB, 900 MB and the whole 8.12 GB (stage134/build134.py, unchanged, five
# processes), the kept cells read it (read139.py), the answers are scored and the rules applied (score139.py).
# Nothing is taught.  MX_ENWIK8, MX_ENWIK9, MX_MORE: enwik8, enwik9 and the cleaned new pages of stage 131;
# MX_LAMA: data.zip of LAMA.  A step that is done is not done again.
E8=${MX_ENWIK8:?the path of enwik8}
E9=${MX_ENWIK9:?the path of enwik9}
MORE=${MX_MORE:?the path of the cleaned new pages of stage 131}
LAMA=${MX_LAMA:?the path of data.zip of LAMA}
cd "$(dirname "$0")"
mkdir -p logs data/ll
MAIN=../stage124/data/models/enwik8__rotate124-foreign-s256-depth2-dm-256-e33.keep
BARE=../stage124/data/models/enwik8__control124-bytes-s256-dm-256-e33.keep
DEV=../stage123/data/models/enwik8__dev-dm-256-e11-foreign.keep
DEV0=../stage116/data/models/enwik8__dev-dm-256-e11-bytes.keep
# The programs are checked on enwik8 itself first: the features prepare139.py makes for it must be those of the source,
# and from them the debug cells must read its valid as they left their training (1.1439 with the library of stage 123,
# 1.2535 without one).  score139.py checks at the end that the probabilities stand at the places of their bytes.
if ! grep -q "^check passed" logs/check139.log 2>/dev/null; then
  OMP_NUM_THREADS=4 python3 prepare139.py --text "$E8" --enwik8 "$E8" --source ../stage114/data/cache-standard \
    --pairs-from $MAIN --cache data/cache-check --compare > logs/check-prepare139.log 2>&1 || exit 1
  grep -q "compare: the features are the same as those of the source" logs/check-prepare139.log || exit 1
  OMP_NUM_THREADS=4 python3 read139.py --text "$E8" --split valid --cache data/cache-check \
    --foreign ../stage123/data/cache-foreign --out data/ll-check --keep $DEV $DEV0 > logs/check-read139.log 2>&1 || exit 1
  grep -q "e11-foreign.keep .* reads enwik8 valid: 1.1439 bits" logs/check-read139.log || exit 1
  grep -q "e11-bytes.keep .* reads enwik8 valid: 1.2535 bits" logs/check-read139.log || exit 1
  python3 -c "import shutil; shutil.rmtree('data/cache-check'); shutil.rmtree('data/ll-check')" || exit 1
  echo "check passed: the features of enwik8 are those of the source; its valid is read at 1.1439 and 1.2535" \
    > logs/check139.log
fi
grep -q "^facts8: " logs/text139.log 2>/dev/null || python3 -I text139.py --lama "$LAMA" --enwik8 "$E8" --enwik9 "$E9" \
  --more "$MORE" --out data > logs/text139.log 2>&1 || exit 1
grep -q "ready: " logs/prepare139.log 2>/dev/null || OMP_NUM_THREADS=4 python3 prepare139.py --text data/facts8 \
  --enwik8 "$E8" --source ../stage114/data/cache-standard --pairs-from $MAIN --cache data/cache-facts \
  > logs/prepare139.log 2>&1 || exit 1
if ! [ -e data/tables/done ]; then
  for k in 8 12 16 24 32; do
    OMP_NUM_THREADS=1 python3 ../stage134/build134.py --enwik8 data/facts8 --enwik9 "$E9" --more "$MORE" \
      --out data/tables --orders $k --sizes 90 900 > logs/build-$k.log 2>&1 &
  done
  wait
  for k in 8 12 16 24 32; do grep -q "build134 done" logs/build-$k.log || exit 1; done
  touch data/tables/done
fi
SIZES=(data/tables/size-*)
WHOLE=${SIZES[$((${#SIZES[@]} - 1))]}
reading() {  # reading LOG LINES SPLIT FOREIGN KEEPS...: done once (FOREIGN "-" for the cells without a library)
  local log=$1 lines=$2 split=$3 foreign=$4
  shift 4
  [ "$(grep -c READ139 "$log" 2>/dev/null)" = "$lines" ] && return 0
  if [ "$foreign" = - ]; then
    OMP_NUM_THREADS=4 python3 read139.py --text data/facts8 --split $split --cache data/cache-facts --out data/ll \
      --keep "$@" > "$log" 2>&1
  else
    OMP_NUM_THREADS=4 python3 read139.py --text data/facts8 --split $split --cache data/cache-facts --out data/ll \
      --foreign $foreign --keep "$@" > "$log" 2>&1
  fi
}
for split in test valid; do
  reading logs/read139-$split-none.log 2 $split - $BARE $DEV0 || exit 1
  for t in "${SIZES[@]}"; do
    if [ "$t" = "$WHOLE" ]; then
      reading logs/read139-$split-$(basename $t).log 2 $split $t $MAIN $DEV || exit 1
    else
      reading logs/read139-$split-$(basename $t).log 1 $split $t $MAIN || exit 1
    fi
  done
done
python3 score139.py | tee logs/decision.txt
