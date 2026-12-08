#!/usr/bin/env bash
# Post-processing for the follow-up study (run after run_followup.py finishes).
# Usage (from the code directory):  bash post_followup.sh ../results_v2
set -u
RES=$(cd "${1:?results root}" && pwd)
PY=$(cd .. && pwd)/.venv/bin/python
export TRAFFIC_RESULTS="$RES" CUDA_DEVICE_ORDER=PCI_BUS_ID
LOG="$RES/logs/post_followup.txt"
echo "$(date '+%m-%d %H:%M:%S') post-processing $RES" | tee -a "$LOG"

# robustness: 4 processes (dataset x model group) on 4 GPUs, then merge
GWN="gwn_both gwn_learned gwn_road gwn_random gwn_random_matched gwn_identity gwn_none"
GWN="$GWN gwn_both_mask gwn_road_mask gwn_none_mask gwn_random_matched_mask gwn_learned_mask gwn_identity_mask"
OTHER="stid stid_compact stgcn dcrnn lstm dlinear stid_mask lstm_mask"
rm -f "$RES"/tables/robustness_part_*.csv "$RES"/tables/robustness.csv   # never leave a stale merge
i=0
for ds in metr-la pems-bay; do
  CUDA_VISIBLE_DEVICES=$(( i % 4 )) $PY robustness.py --datasets $ds --models $GWN \
      --out robustness_part_${ds}_gwn.csv >> "$LOG" 2>&1 &
  i=$((i+1))
  CUDA_VISIBLE_DEVICES=$(( i % 4 )) $PY robustness.py --datasets $ds --models $OTHER \
      --out robustness_part_${ds}_other.csv >> "$LOG" 2>&1 &
  i=$((i+1))
done
wait
$PY -c "
import glob, os, sys
import pandas as pd
parts = sorted(glob.glob(os.path.join('$RES', 'tables', 'robustness_part_*.csv')))
if len(parts) != 4:
    sys.exit(f'expected 4 robustness parts, got {parts}')
df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
df.to_csv(os.path.join('$RES', 'tables', 'robustness.csv'), index=False)
print('robustness rows', len(df), 'from', len(parts), 'parts')
" >> "$LOG" 2>&1 || echo "[FAIL] robustness merge" | tee -a "$LOG"

for step in aggregate.py analysis.py figures.py summary.py significance.py; do
  echo "$(date '+%m-%d %H:%M:%S') $step" >> "$LOG"
  $PY $step >> "$LOG" 2>&1 || echo "[FAIL] $step" | tee -a "$LOG"
done
echo "$(date '+%m-%d %H:%M:%S') graph_diagnostics.py" >> "$LOG"
CUDA_VISIBLE_DEVICES=0 $PY graph_diagnostics.py >> "$LOG" 2>&1 || echo "[FAIL] graph_diagnostics.py" | tee -a "$LOG"
echo "$(date '+%m-%d %H:%M:%S') post-processing done" | tee -a "$LOG"
