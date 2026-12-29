#!/bin/bash
# A trial of the new links of run225.sh on the first 400 000 bytes of alone8, one thread: the cell of stage 216
# reads the text, the reader of stage 216 is taught two steps further on it and answers the dev half.
R=/home/user/MX-Project/research_m5/results
D=SCRATCH/trial
RUNG=$R/stage216/data/work/rungs/256-356-1
COUNTS=$R/stage146/data/word-counts.npz
VECTORS=$R/stage201/data/vectors/counted-00900.npz
BYTES=400000
mkdir -p $D/states $D/cache $D/heads $D/answers $D/probes $D/logs || exit 1
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MX_RESULTS=$R
t0=$(date +%s)
if ! [ -e $D/states/alone/done ]; then
  python3 $R/stage216/cell216.py states --cell $RUNG/cell.pt --kind mix --vectors $VECTORS \
    --text $R/stage162/data/alone8 --probes $R/stage162/data/alone-probes.jsonl --out $D/states/alone \
    --bytes $BYTES --device cpu > $D/logs/states-alone.log 2>&1
  echo "states exit $? $(( $(date +%s) - t0 )) s"; tail -n 1 $D/logs/states-alone.log | cut -c1-300
fi
if ! [ -s $D/cache/alone.npz ]; then
  python3 -c 'import json, sys
limit = int(sys.argv[3]) - 2000
with open(sys.argv[1]) as fh, open(sys.argv[2], "w") as out:
    out.writelines(line for line in fh if (lambda p: p["at"] + p["length"] < limit)(json.loads(line)))' \
    $R/stage162/data/alone-probes.jsonl $D/probes/alone.jsonl $BYTES || exit 1
  python3 $R/stage186/free186.py collect --prefix --relative --counts $COUNTS --states $D/states/alone \
    --probes $D/probes/alone.jsonl --out $D/cache/alone.npz > $D/logs/collect-alone.log 2>&1
  echo "collect exit $? $(( $(date +%s) - t0 )) s"; tail -n 1 $D/logs/collect-alone.log | cut -c1-200
fi
if ! [ -s $D/heads/trial.pt ]; then
  python3 $R/stage210/tune210.py --span $RUNG/reader.pt --counts $COUNTS --school $D/states/alone \
    --school-cache $D/cache/alone.npz --dev $D/states/alone --dev-cache $D/cache/alone.npz \
    --gold $R/stage175/data/gold.json --take 256 --steps 2 --epochs 1 --device cpu --out $D/heads/trial.pt \
    > $D/logs/tune-trial.log 2>&1
  echo "tune exit $? $(( $(date +%s) - t0 )) s"; tail -n 3 $D/logs/tune-trial.log | cut -c1-260
fi
for w in cell trial; do
  head=$RUNG/reader.pt; [ $w = trial ] && head=$D/heads/trial.pt
  python3 $R/stage177/span177.py read --span $head --counts $COUNTS --states $D/states/alone \
    --cache $D/cache/alone.npz --device cpu --out $D/answers/$w.alone.jsonl --part dev > $D/logs/read-$w.log 2>&1
  echo "read $w exit $? $(( $(date +%s) - t0 )) s"; grep "SPAN177 .* reads " $D/logs/read-$w.log | sed 's/.* reads /reads /' | cut -c1-200
done
python3 -c 'import json, sys
was = {}
with open(sys.argv[1]) as fh:
    for line in fh:
        a = json.loads(line)
        was[a["uuid"]] = a["answer"]
same = total = 0
with open(sys.argv[2]) as fh:
    for line in fh:
        a = json.loads(line)
        total += 1
        same += was[a["uuid"]] == a["answer"]
print("the reader of stage 216 gives the answer it gave there at %d of %d questions" % (same, total))' \
  $RUNG/answers/reader.alone.jsonl $D/answers/cell.alone.jsonl
echo "trial end $(( $(date +%s) - t0 )) s"
