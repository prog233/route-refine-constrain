#!/usr/bin/env bash
# Commit all changes and push to origin/main.
# Usage: bash scripts/git_commit_push.sh "commit message"
set -euo pipefail
MSG="${1:?usage: git_commit_push.sh <message>}"
git add -A
if git diff --cached --quiet; then
  echo "nothing to commit"
else
  git commit -m "${MSG}"
fi
git push origin main
