#!/usr/bin/env bash
# The 4 Hz label-efficiency sweep split across parallel processes, as run for
# the camera-ready version. Needs derived/encoder_4hz.pt (tasks/phase4_pretrain.py
# with NS_HZ=4). Each process writes its own reports/audit/phase5_sweep_4hz_<tag>.csv;
# tasks/make_paper_numbers.py combines them into phase5_sweep_4hz.csv.
#
# The fine-tune and untrained arms are run at the two ends of the grid, 25
# episodes and all of them, for each of three seeds, one process per cell on a
# single thread each (the most efficient setting for this small network). The
# linear probe is cheap and is run on the full grid. A filtered run draws the
# same episodes as a full run, so splitting does not change any result.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=".venv/Scripts/python.exe"; [ -x "$PY" ] || PY="python"
LOG="reports/camera_ready_logs"; mkdir -p "$LOG"
SIZES="${NS_EPISODES:-25 138}"
THREADS="${NS_THREADS:-1}"

if [ ! -f reports/audit/phase5_sweep_4hz_probe.csv ]; then
  NS_HZ=4 NS_THREADS=2 NS_SEEDS=0,1,2 NS_ARMS=probe NS_TAG=_probe \
    "$PY" -u tasks/phase5_finetune.py > "$LOG/5_sweep_4hz_probe.log" 2>&1 &
fi
for n in $SIZES; do
  for seed in 0 1 2; do
    for arm in finetune scratch; do
      tag="_${arm}_s${seed}_e${n}"
      NS_HZ=4 NS_THREADS=$THREADS NS_SEEDS=$seed NS_ARMS=$arm NS_EPISODES=$n \
        NS_TAG="$tag" \
        "$PY" -u tasks/phase5_finetune.py > "$LOG/5_sweep_4hz${tag}.log" 2>&1 &
    done
  done
done
wait
echo "[$(date +%H:%M:%S)] 4 Hz sweep finished"
