#!/usr/bin/env bash
# Post-processing for round 3 (rewired GWN graphs, STGCN/DCRNN graph controls).
# Run after run_followup.py has finished. No robustness re-run is needed: the
# new runs are not part of the robustness study.
# Usage (from the code directory):  bash post_round3.sh ../results_v2
set -u
RES=$(cd "${1:?results root}" && pwd)   # resolve before changing directory
cd "$(dirname "$0")"
PY=$(cd .. && pwd)/.venv/bin/python
export TRAFFIC_RESULTS="$RES"
LOG="$RES/logs/post_round3.txt"
echo "$(date '+%m-%d %H:%M:%S') post-processing round 3 in $RES" | tee -a "$LOG"
for step in aggregate.py analysis.py significance.py summary.py; do
  echo "$(date '+%m-%d %H:%M:%S') $step" >> "$LOG"
  $PY $step >> "$LOG" 2>&1 || echo "[FAIL] $step" | tee -a "$LOG"
done
$PY ../coursework/report/scripts/make_tables.py >> "$LOG" 2>&1 || echo "[FAIL] make_tables.py" | tee -a "$LOG"
echo "$(date '+%m-%d %H:%M:%S') post-processing done" | tee -a "$LOG"
