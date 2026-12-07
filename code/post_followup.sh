#!/usr/bin/env bash
# Post-processing for the follow-up study (run after run_followup.py finishes).
# Usage (from the code directory):  bash post_followup.sh ../results_v2 [gpu]
set -u
RES=$(cd "${1:?results root}" && pwd)
GPU=${2:-2}
PY=$(cd .. && pwd)/.venv/bin/python
export TRAFFIC_RESULTS="$RES"
LOG="$RES/logs/post_followup.txt"
echo "$(date '+%m-%d %H:%M:%S') post-processing $RES" | tee -a "$LOG"

# robustness: one process per dataset, then merge
CUDA_VISIBLE_DEVICES=$GPU $PY robustness.py --datasets metr-la --out robustness_metr-la.csv >> "$LOG" 2>&1 &
CUDA_VISIBLE_DEVICES=$GPU $PY robustness.py --datasets pems-bay --out robustness_pems-bay.csv >> "$LOG" 2>&1 &
wait
$PY - <<EOF >> "$LOG" 2>&1
import pandas as pd, os
t = os.path.join("$RES", "tables")
df = pd.concat([pd.read_csv(os.path.join(t, f"robustness_{d}.csv")) for d in ("metr-la", "pems-bay")])
df.to_csv(os.path.join(t, "robustness.csv"), index=False)
print("robustness rows", len(df))
EOF

for step in aggregate.py analysis.py figures.py summary.py; do
  echo "$(date '+%m-%d %H:%M:%S') $step" >> "$LOG"
  $PY $step >> "$LOG" 2>&1 || echo "[FAIL] $step" | tee -a "$LOG"
done
echo "$(date '+%m-%d %H:%M:%S') post-processing done" | tee -a "$LOG"
