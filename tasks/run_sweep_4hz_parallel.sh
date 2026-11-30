#!/usr/bin/env bash
# The 4 Hz label-efficiency sweep split across parallel processes, as run for
# the camera-ready version. Needs derived/encoder_4hz.pt (tasks/phase4_pretrain.py
# with NS_HZ=4). Each process writes its own reports/audit/phase5_sweep_4hz_<tag>.csv;
# tasks/make_paper_numbers.py combines them into phase5_sweep_4hz.csv.
#
# The fine-tune and untrained arms are run at the two ends of the grid, 25
# episodes and all of them, for each of three seeds. The linear probe is cheap
# and is run on the full grid.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=".venv/Scripts/python.exe"; [ -x "$PY" ] || PY="python"
LOG="reports/camera_ready_logs"; mkdir -p "$LOG"
SIZES="${NS_EPISODES:-25,138}"

NS_HZ=4 NS_THREADS=2 NS_SEEDS=0,1,2 NS_ARMS=probe NS_TAG=_probe \
  "$PY" -u tasks/phase5_finetune.py > "$LOG/5_sweep_4hz_probe.log" 2>&1 &
for seed in 0 1 2; do
  for arm in finetune scratch; do
    NS_HZ=4 NS_THREADS=4 NS_SEEDS=$seed NS_ARMS=$arm NS_EPISODES=$SIZES \
      NS_TAG="_${arm}_s${seed}" \
      "$PY" -u tasks/phase5_finetune.py > "$LOG/5_sweep_4hz_${arm}_s${seed}.log" 2>&1 &
  done
done
wait
echo "[$(date +%H:%M:%S)] 4 Hz sweep finished"
