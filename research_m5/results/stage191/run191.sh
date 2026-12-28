#!/bin/bash
# Stage 191: the check of the index of the library (index191.py) against the pass over it.
#
#   1. the library is sorted once: all 900 MB when the disk has 7 GB free, the first 90 MB otherwise;
#   2. for the head of alone8 (its first 312 500 bytes, the layout of stage190/short190.py) and for the eight
#      made-up pages of colab/pages_189.json the tables of the library are made twice, by the pass (tables153.py,
#      three processes) and from the index (four): with the library of 90 MB for both texts and, when the index
#      holds it, of 900 MB for the head;
#   3. same191.py compares the files of the tables; decide191.py reads the rules E and S of README.
#
#   MX_ENWIK8, MX_ENWIK9   as everywhere;  MX_WHOLE  1 or 0: the whole library or 90 MB, whatever the disk
E8=${MX_ENWIK8:?the path of enwik8}
E9=${MX_ENWIK9:?the path of enwik9}
E8=$(readlink -f "$E8"); E9=$(readlink -f "$E9")
cd "$(dirname "$0")" || exit 1
R=..
M5=../..
D=data
L=logs
LAUNCH=$R/stage190/short190.py
ALONE=$R/stage162/data/alone8
PAGES=$M5/colab/pages_189.json
WANT=b1ecf8451d5c5493945f411c2b8d2f592d495ce5a96ec5100ba4c1abc7165275
say() { echo "$(date -u +%H:%M:%S) $*"; }
mkdir -p $D $L || exit 1
for f in "$E8" "$E9" $ALONE $PAGES $LAUNCH; do
  [ -s "$f" ] || { echo "$f is not there"; exit 1; }
done
[ "$(sha256sum $ALONE | cut -c1-64)" = $WANT ] || { echo "alone8 is not the text of stage 162"; exit 1; }
free=$(df -BM --output=avail $D | tail -1 | tr -dc 0-9)
[ "$free" -ge 1500 ] || { echo "the disk has $free MB free, the run asks for 1500"; exit 1; }
WHOLE=${MX_WHOLE:-$([ "$free" -ge 7000 ] && echo 1 || echo 0)}
unset MX_TOPS MX_SHORT

# the text of the made-up pages
python3 -I $R/stage189/text189.py --pages $PAGES --enwik8 "$E8" --out $D/own > $L/text189.log 2>&1 \
  || { echo "text189.py failed: $L/text189.log"; exit 1; }
TAKE=$(sed -n 's/^own8: .*the pages take \([0-9][0-9]*\) bytes of .*/\1/p' $L/text189.log)
[ -n "$TAKE" ] || { echo "text189.py does not say how many bytes the pages take"; exit 1; }
OWN=$((TAKE + 1024))

# 1. the index
t=$(date +%s)
if [ "$WHOLE" = 1 ]; then
  OMP_NUM_THREADS=1 python3 index191.py build --enwik9 "$E9" --out $D/index --jobs 3 > $L/build.log 2>&1
else
  OMP_NUM_THREADS=1 python3 index191.py build --enwik9 "$E9" --out $D/index --mb 90 --jobs 2 > $L/build.log 2>&1
fi
grep -q "index191 build done" $L/build.log || { echo "the index failed: $L/build.log"; tail -n 5 $L/build.log; exit 1; }
BUILD=$(( $(date +%s) - t ))
SIZE=$(du -sm $D/index | cut -f1)
say "the index ($free MB were free): $(grep "index191 build done" $L/build.log | sed 's/.*done: //'), $SIZE MB, $BUILD s"

# 2. the tables both ways
both() {  # both NAME TEXT SHORT MB: the tables of a text by the pass and from the index; MB is 90 or 0 (all)
  name=$1; text=$2; short=$3; mb=$4
  if [ "$mb" = 90 ]; then sizes="--sizes 90 --last 90"; folder=size-00090; else sizes=""; folder=size-00900; fi
  t=$(date +%s)
  MX_SHORT=$short OMP_NUM_THREADS=1 python3 $LAUNCH $R/stage153/tables153.py --also $text -- --enwik8 "$E8" \
    --enwik9 "$E9" --out $D/pass-$name --orders 32 24 16 $sizes > $L/pass-$name-32.log 2>&1 &
  p1=$!
  MX_SHORT=$short OMP_NUM_THREADS=1 python3 $LAUNCH $R/stage153/tables153.py --also $text -- --enwik8 "$E8" \
    --enwik9 "$E9" --out $D/pass-$name --orders 12 $sizes > $L/pass-$name-12.log 2>&1 &
  p2=$!
  MX_SHORT=$short OMP_NUM_THREADS=1 python3 $LAUNCH $R/stage153/tables153.py --also $text -- --enwik8 "$E8" \
    --enwik9 "$E9" --out $D/pass-$name --orders 8 $sizes > $L/pass-$name-8.log 2>&1 &
  p3=$!
  wait $p1 $p2 $p3
  for g in 32 12 8; do
    grep -q "library133 done\|library133 stopped" $L/pass-$name-$g.log \
      || { echo "the pass failed: $L/pass-$name-$g.log"; return 1; }
  done
  PASS=$(( $(date +%s) - t ))
  t=$(date +%s)
  MX_SHORT=$short OMP_NUM_THREADS=1 python3 $LAUNCH index191.py tables --index $D/index --enwik9 "$E9" \
    --enwik8 "$E8" --also $text --out $D/index-$name --mb $mb --jobs 4 > $L/index-$name.log 2>&1
  grep -q "index191 tables done" $L/index-$name.log || { echo "the index failed: $L/index-$name.log"; return 1; }
  INDEX=$(( $(date +%s) - t ))
  python3 same191.py --name $name --a $D/pass-$name/$folder --b $D/index-$name/$folder --out $L/same-$name.json \
    > $L/same-$name.log 2>&1 || { echo "same191.py failed: $L/same-$name.log"; return 1; }
  cat $L/same-$name.log
  echo "{\"pass\": $PASS, \"index\": $INDEX}" > $L/seconds-$name.json
  say "$name: the pass $PASS s, the index $INDEX s"
}
both head90 $ALONE 312500 90 || exit 1
both pages90 $D/own/own8 $OWN 90 || exit 1
if [ "$WHOLE" = 1 ]; then
  both head900 $ALONE 312500 0 || exit 1
fi

# 3. the rules
echo "{\"build\": $BUILD, \"mb\": $SIZE, \"whole\": $WHOLE}" > $L/index.json
python3 decide191.py --logs $L > $L/decision.txt 2> $L/decide.err || { echo "decide191.py failed: $L/decide.err"; exit 1; }
cat $L/decision.txt
say "run191 done"
