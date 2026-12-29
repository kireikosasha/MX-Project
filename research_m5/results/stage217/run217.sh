#!/bin/bash
# Stage 217 (README): a route without weights.  One core, seconds; no reader is run -- the answers the three readers
# of stage 210 gave are on the disk, the route chooses one of them for every question.
#   bash run217.sh dev    the questions are described (data/questions.npz), the law is chosen on the design
#                         questions and written to law.json, the dev parts are read: logs/dev.txt
#   bash run217.sh test   the test parts are read with the law of law.json: the rules R, W, S, N -- logs/test.txt
# MX_SQUAD: the folder with train-v1.1.json and dev-v1.1.json.  MX_MRQA: the folder with the nine dev files of MRQA
# and train/NaturalQuestionsShort.jsonl.gz, train/HotpotQA.jsonl.gz.  The files of other people are read with -I.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
MODE=${1:?dev or test}
SQUAD=${MX_SQUAD:?the folder with the files of SQuAD}
MRQA=${MX_MRQA:?the folder with the files of MRQA}
D=$HERE/data
L=$HERE/logs
mkdir -p "$D" "$L" || exit 1
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
if ! [ -s "$D/questions.npz" ]; then
  python3 -I -B "$HERE/route217.py" describe --out "$D/questions.npz" --squad "$SQUAD" --mrqa "$MRQA" \
    > "$L/describe.txt" 2> "$L/describe.err" || { echo "describe failed"; tail -n 5 "$L/describe.err"; exit 1; }
fi
case "$MODE" in
  dev) ;;
  test) [ -s "$HERE/law.json" ] || { echo "law.json is not there: the law is chosen by run217.sh dev"; exit 1; };;
  *) echo "dev or test, not $MODE"; exit 1;;
esac
python3 -I -B "$HERE/route217.py" decide --questions "$D/questions.npz" --part "$MODE" --law "$HERE/law.json" \
  > "$L/$MODE.txt" 2> "$L/$MODE.err" || { echo "decide failed"; tail -n 5 "$L/$MODE.err"; exit 1; }
cat "$L/$MODE.txt"
