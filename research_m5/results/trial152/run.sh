#!/bin/bash
# The trial of the window after stage 148 (its bar and outcome are in README): the second reading of stage 148 on top
# of seek-squad, taught in the school of real questions, with the counted vectors of the words (w), with the vectors
# and a look at the words of the question (wa), and the form of stage 148 itself with another seed (r1, the measure
# of the noise).  Only the dev half is read.  Needs the vectors of trial151 (data/vectors.npz there).
cd "$(dirname "$0")" || exit 1
A=../stage145
B=../stage144
C=../stage146
Q=../stage148
V=../trial151/data/vectors.npz
mkdir -p data/cache data/heads logs
ulimit -v 18500000
export OMP_NUM_THREADS=1
for pair in $A/data/states/squad-school:squad-school $B/data/states/plain:plain $A/data/states/squad-valid:squad-valid; do
  share=""
  [ "${pair##*:}" = plain ] && share="--share 0.3"
  [ -s data/cache/squad.${pair##*:}.npz ] || python3 $Q/point148.py collect --first $C/data/heads/seek-squad.pt \
    --counts $C/data/word-counts.npz --states ${pair%%:*} --out data/cache/squad.${pair##*:}.npz $share \
    > logs/collect-${pair##*:}.log 2>&1 &
done
wait
ARGS="teach --first $C/data/heads/seek-squad.pt --counts $C/data/word-counts.npz --raw
  --school $A/data/states/squad-school --school-cache data/cache/squad.squad-school.npz
  --plain $B/data/states/plain --plain-cache data/cache/squad.plain.npz
  --dev $A/data/states/squad-valid --dev-cache data/cache/squad.squad-valid.npz
  --probes $A/data/school-probes.jsonl"
python3 point152.py --vectors $V $ARGS --out data/heads/w.pt > logs/teach-w.log 2>&1 &
python3 point152.py --vectors $V --ask 24 $ARGS --out data/heads/wa.pt > logs/teach-wa.log 2>&1 &
python3 $Q/point148.py $ARGS --seed 1 --out data/heads/r1.pt > logs/teach-r1.log 2>&1 &
wait
OMP_NUM_THREADS=2 python3 gap.py --vectors $V again-squad=$Q/data/heads/again-squad.pt r1=data/heads/r1.pt \
  w=data/heads/w.pt wa=data/heads/wa.pt | tee logs/gap.txt
