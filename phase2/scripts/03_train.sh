#!/usr/bin/env bash
# Lab 8 step 3.4 / Lab 9 step 2.3: submit the job, wait, download what it logged.
# Usage: bash phase2/scripts/03_train.sh pilot   (10% of sessions, 1 depth: a quick cloud check)
#        bash phase2/scripts/03_train.sh full    (all rows: the run you register)
set -euo pipefail
MODE=${1:-full}
COMMIT=$(git -C "$P2" rev-parse HEAD)
git -C "$P2" diff --quiet HEAD -- . || echo "WARNING: uncommitted changes in phase2/ - commit and push first, so git_commit is true"
SET=(inputs.git_commit=$COMMIT display_name=train-$MODE)
[ "$MODE" = pilot ] && SET+=(inputs.sample_frac=0.1 inputs.max_depths=6 inputs.bootstrap=200)
JOB=$(az ml job create -f "$P2/project/job.yml" --set "${SET[@]}" --query name -o tsv)
echo "$JOB" > "$P2/.job_$MODE"
echo "job ($MODE): $JOB   commit $COMMIT"
echo "watch: ml.azure.com -> Jobs -> cart-conversion-phase2 -> $JOB -> Outputs + logs -> user_logs/std_log.txt"
while :; do
  S=$(az ml job show -n "$JOB" --query status -o tsv)
  echo "  $(date +%H:%M:%S) $S"
  case "$S" in Completed) break;; Failed|Canceled|NotResponding) echo "read user_logs/std_log.txt in the studio"; exit 1;; esac
  sleep 30
done
D="$P2/runs/$JOB"; mkdir -p "$D"
# 'az ml job download --all' fails in some CLI versions (BatchGetResolvedUrisDto 'values'): use MLflow instead
(cd "$P2/project" && python3 download_run.py "$JOB")
LOG=$(find "$D" -name std_log.txt | head -1); [ -n "$LOG" ] && grep -E "^(splits|trial|model|test |AUC|latency| cart_date|20)" "$LOG" || true
