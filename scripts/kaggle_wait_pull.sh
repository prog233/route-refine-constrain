#!/usr/bin/env bash
# Wait for a Kaggle kernel to finish and pull its outputs (no push).
# Usage: bash scripts/kaggle_wait_pull.sh <notebook_name> [timeout_min]
# Auth comes from the environment / ~/.kaggle/kaggle.json — never stored here.
set -uo pipefail
NAME="${1:?usage: kaggle_wait_pull.sh <name> [timeout_min]}"
TO="${2:-90}"
command -v kaggle >/dev/null 2>&1 || pip install -q kaggle
ID="koushikrudra/rrc-${NAME//_/-}"
deadline=$(( $(date +%s) + TO * 60 ))
while true; do
  st="$(kaggle kernels status "${ID}" 2>&1 | tail -1)"
  echo "$(date '+%H:%M:%S') ${st}"
  if grep -qiE 'complete|error|cancel' <<<"${st}"; then break; fi
  if (( $(date +%s) > deadline )); then echo "TIMEOUT"; exit 2; fi
  sleep 45
done
mkdir -p "results/${NAME}"
kaggle kernels output "${ID}" -p "results/${NAME}" 2>&1 | tail -2
echo "[done] results/${NAME}"
