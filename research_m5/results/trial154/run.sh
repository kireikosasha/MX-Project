#!/bin/bash
# A trial after stage 149 (its bar is in README): the second reading of trial152 on top of seek-squad, taught in the
# school of real questions, with the public GloVe vectors of the words in place of the counted ones: the vectors of
# the words of the found place (g), the vectors and a look at the words of the question (ga), and ga with another
# seed (ga1, the measure of the noise).  Only the dev half is read.
#
#   python3 -I glove154.py --zip glove.6B.zip --out data/glove100.npz --school ../stage145/data/school8
#   bash run.sh collect     the first readings of seek-squad, one after another (they may be made ahead)
#   bash run.sh             the three readers at once
cd "$(dirname "$0")" || exit 1
A=../stage145
B=../stage144
C=../stage146
Q=../stage148
COUNTS=$C/data/word-counts.npz
VEC=data/glove100.npz
ulimit -v 18500000
mkdir -p data/cache data/heads logs
[ -s $VEC ] || { echo "the vectors $VEC are not there (glove154.py)"; exit 1; }
[ -s $C/data/heads/seek-squad.pt ] && [ -s $COUNTS ] || { echo "seek-squad of stage 146 is not there"; exit 1; }
for s in $A/data/states/squad-school $A/data/states/squad-valid $B/data/states/plain; do
  [ -e $s/done ] || { echo "the kept states $s are not there"; exit 1; }
done

collect() {  # collect TEXT STATES [--share S]: the first reading of a text by seek-squad
  local text=$1 states=$2
  shift 2
  grep -q "POINT148 collect " logs/collect-$text.log 2>/dev/null && [ -s data/cache/$text.npz ] && return 0
  python3 $Q/point148.py collect --first $C/data/heads/seek-squad.pt --counts $COUNTS --states $states \
    --out data/cache/$text.npz "$@" > logs/collect-$text.log 2>&1
}
collect squad-valid $A/data/states/squad-valid || exit 1
collect squad-school $A/data/states/squad-school || exit 1
collect plain $B/data/states/plain --share 0.3 || exit 1
[ "$1" = collect ] && exit 0

ARGS="teach --first $C/data/heads/seek-squad.pt --counts $COUNTS --raw
  --school $A/data/states/squad-school --school-cache data/cache/squad-school.npz
  --plain $B/data/states/plain --plain-cache data/cache/plain.npz
  --dev $A/data/states/squad-valid --dev-cache data/cache/squad-valid.npz
  --probes $A/data/school-probes.jsonl"
export OMP_NUM_THREADS=1
python3 point154.py --vectors $VEC --numbers 100 $ARGS --out data/heads/g.pt > logs/teach-g.log 2>&1 &
python3 point154.py --vectors $VEC --numbers 100 --ask 24 $ARGS --out data/heads/ga.pt > logs/teach-ga.log 2>&1 &
python3 point154.py --vectors $VEC --numbers 100 --ask 24 $ARGS --seed 1 --out data/heads/ga1.pt \
  > logs/teach-ga1.log 2>&1 &
wait
for n in g ga ga1; do
  grep -q "POINT148 teach done" logs/teach-$n.log || { echo "the reader $n did not finish"; exit 1; }
done
echo "trial154 done $(date -u)"
