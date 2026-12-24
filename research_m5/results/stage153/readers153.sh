#!/bin/bash
# Stage 153 (named in README before the run), the second readers: after chain153.sh, three readers are taught by
# reader153.py (on a graphics card if there is one) on top of the first reading MX_FIRST, with the seed 0:
#   r64-one   the reader of stage 148 (64 units, one layer) in the school of stage 145 alone;
#   r64-all   the same reader in all the school texts;
#   r256-all  256 units in two layers, all the school texts.
# Each is read on the real questions by stage148/point148.py read, unchanged; the one the dev half likes most
# (decide153.py --choose) reads the test of enwik8 too.
# The variables of chain153.sh, and: MX_DEVICE (auto: the card if there is one), MX_TABLES (same: the states of the
# cell are kept on the device of the reader; cpu: in the memory of the machine), MX_EPOCHS (default 6), MX_BLOCKS (a
# trial: so many blocks an epoch).  A step that is done is not done again.
W=${MX_WORK:?the folder everything is kept in}
SEEK=${MX_SEEK:?the ready pointer seek-squad}
FIRST=${MX_FIRST:-$SEEK}
CORES=${MX_CORES:-2}
QUICK=${MX_QUICK:-0}
DEVICE=${MX_DEVICE:-auto}
TABLES=${MX_TABLES:-same}
EPOCHS=${MX_EPOCHS:-6}
BLOCKS=${MX_BLOCKS:-0}
cd "$(dirname "$0")" || exit 1
R=..
L=$W/logs
F=$(basename "$FIRST" .pt)
C=$W/cache/$F
H=$W/heads/$F
COUNTS=$W/word-counts.npz
mkdir -p "$H" "$W/ll" || exit 1
grep -q "chain153 done" "$L/chain153.log" 2>/dev/null || [ -s "$C/squad-valid.npz" ] || { echo "chain153.sh first"; exit 1; }
say() { echo "$(date -u +%H:%M:%S) $*"; }

ONE=$W/states/squad-school
ONEC=$C/squad-school.npz
ALL=$ONE
ALLC=$ONEC
for s in "$W"/states/school-[2-9]; do
  [ -e "$s/done" ] && [ -s "$C/$(basename "$s").npz" ] || continue
  ALL="$ALL $s"
  ALLC="$ALLC $C/$(basename "$s").npz"
done
TRIAL=""
[ "$BLOCKS" != 0 ] && TRIAL="--blocks $BLOCKS"

reader() {  # reader NAME HIDDEN LAYERS --school STATES... --school-cache CACHES...
  local name=$1 hidden=$2 layers=$3
  shift 3
  grep -q "READER153 teach done" "$L/teach-$F-$name.log" 2>/dev/null && [ -s "$H/$name.pt" ] && return 0
  OMP_NUM_THREADS=$CORES python3 reader153.py --first "$FIRST" --counts "$COUNTS" --plain "$W/states/plain" \
    --plain-cache "$C/plain.npz" --dev "$W/states/squad-valid" --dev-cache "$C/squad-valid.npz" \
    --probes "$W/school/school-probes.jsonl" --out "$H/$name.pt" --hidden "$hidden" --layers "$layers" \
    --epochs "$EPOCHS" --device "$DEVICE" --tables "$TABLES" $TRIAL "$@" > "$L/teach-$F-$name.log" 2>&1
  if [ "$TABLES" = same ] && grep -qi "out of memory" "$L/teach-$F-$name.log"; then
    # the card is too small for the states of all the texts: they stay in the memory of the machine
    say "$name: the card is out of memory, the states of the cell are kept in the memory of the machine"
    TABLES=cpu
    reader "$name" "$hidden" "$layers" "$@"
    return
  fi
  grep -q "READER153 teach done" "$L/teach-$F-$name.log"
}
reader r64-one 64 1 --school $ONE --school-cache $ONEC || { echo "r64-one failed: $L/teach-$F-r64-one.log"; exit 1; }
say "r64-one: $(tail -n 1 "$L/teach-$F-r64-one.log" | cut -c1-160)"
reader r64-all 64 1 --school $ALL --school-cache $ALLC || { echo "r64-all failed: $L/teach-$F-r64-all.log"; exit 1; }
say "r64-all: $(tail -n 1 "$L/teach-$F-r64-all.log" | cut -c1-160)"
reader r256-all 256 2 --school $ALL --school-cache $ALLC || { echo "r256-all failed: $L/teach-$F-r256-all.log"; exit 1; }
say "r256-all: $(tail -n 1 "$L/teach-$F-r256-all.log" | cut -c1-160)"

# the readers read the real questions, two at a time
read2() {  # read2 NAME TEXT
  grep -q "POINT148 .* reads " "$L/read-$F-$1-$2.log" 2>/dev/null && [ -s "$W/ll/$F.$1.$2.npy" ] && return 0
  OMP_NUM_THREADS=1 python3 $R/stage148/point148.py read --first "$FIRST" --again "$H/$1.pt" --counts "$COUNTS" \
    --states "$W/states/$2" --out "$W/ll/$F.$1.$2.npy" > "$L/read-$F-$1-$2.log" 2>&1
}
read2 r64-one squad-valid &
read2 r64-all squad-valid &
wait
read2 r256-all squad-valid
for name in r64-one r64-all r256-all; do
  grep -q "POINT148 .* reads " "$L/read-$F-$name-squad-valid.log" || { echo "the reading failed: $L/read-$F-$name-squad-valid.log"; exit 1; }
done
BEST=$(python3 decide153.py --work "$W" --first "$FIRST" --choose | tail -n 1)
case "$BEST" in r64-one|r64-all|r256-all) ;; *) echo "no reader is chosen"; exit 1;; esac
say "the dev half likes $BEST most"
if [ "$QUICK" != 1 ]; then
  read2 "$BEST" enwik8-test || { echo "the reading failed: $L/read-$F-$BEST-enwik8-test.log"; exit 1; }
fi
say "readers153 done"
