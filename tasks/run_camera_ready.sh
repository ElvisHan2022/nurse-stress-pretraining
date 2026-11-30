#!/usr/bin/env bash
# Camera-ready reruns requested by the NewInML programme chairs.
# Run from the repository root:  bash tasks/run_camera_ready.sh
# Each step logs to reports/camera_ready_logs/ and the chain stops on the first error.
#
# Two independent chains run side by side. The tuned positive-unlabelled
# learner is a small network that runs fastest on one CPU thread; the
# pretraining chain uses convolutions that gain from several threads.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=".venv/Scripts/python.exe"; [ -x "$PY" ] || PY="python"
LOG="reports/camera_ready_logs"; mkdir -p "$LOG"
CONV_THREADS="${NS_CONV_THREADS:-12}"

step () {
  local name="$1"; shift
  echo "[$(date +%H:%M:%S)] start  $name"
  env "$@" > "$LOG/$name.log" 2>&1
  echo "[$(date +%H:%M:%S)] done   $name"
}

# Chain A. Tune the positive-unlabelled arm (nested leave-one-participant-out).
step 1_pu_tuned NS_THREADS=1 "$PY" -u tasks/phase3_pu_tuned.py &
PU=$!

# Chain B. Label-efficiency sweep at 1 Hz over three seeds, then the same
# encoder design at the native 4 Hz of skin conductance.
step 2_sweep_1hz    NS_THREADS=$CONV_THREADS NS_HZ=1 NS_SEEDS=0,1,2 "$PY" -u tasks/phase5_finetune.py
step 3_corpus_4hz   NS_HZ=4 "$PY" -u tasks/phase4_corpus.py
step 4_pretrain_4hz NS_THREADS=$CONV_THREADS NS_HZ=4 "$PY" -u tasks/phase4_pretrain.py
step 5_sweep_4hz    NS_THREADS=$CONV_THREADS NS_HZ=4 NS_SEEDS=0,1,2 "$PY" -u tasks/phase5_finetune.py

wait "$PU"
echo "[$(date +%H:%M:%S)] all steps finished"
