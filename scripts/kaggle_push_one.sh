#!/usr/bin/env bash
# Push one notebook to Kaggle, wait for completion, pull outputs.
# Usage: bash scripts/kaggle_push_one.sh 00_env_check [timeout_minutes]
# Requires: KAGGLE_API_TOKEN (or ~/.kaggle/kaggle.json) and the kaggle CLI.
set -euo pipefail

NAME="${1:?usage: kaggle_push_one.sh <notebook_name> [timeout_min]}"
TIMEOUT_MIN="${2:-60}"
KERNEL_ID="koushikrudra/rrc-${NAME//_/-}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

mkdir -p "kaggle/${NAME}"
cp "notebooks/${NAME}.ipynb" "kaggle/${NAME}/${NAME}.ipynb"

echo "[push] ${KERNEL_ID}"
kaggle kernels push -p "kaggle/${NAME}"

echo "[wait] polling status (timeout ${TIMEOUT_MIN} min)"
deadline=$(( $(date +%s) + TIMEOUT_MIN * 60 ))
while true; do
  status="$(kaggle kernels status "${KERNEL_ID}" 2>&1 | tail -1)"
  echo "$(date '+%H:%M:%S') ${status}"
  if grep -qiE 'complete|error|cancel' <<<"${status}"; then break; fi
  if (( $(date +%s) > deadline )); then echo "TIMEOUT"; exit 2; fi
  sleep 60
done

mkdir -p "results/${NAME}"
kaggle kernels output "${KERNEL_ID}" -p "results/${NAME}"
echo "[done] outputs in results/${NAME}"
