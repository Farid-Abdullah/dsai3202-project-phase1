#!/usr/bin/env bash
# Lab 9 step 4.1: write the registration file FROM THE RUN (model_yml.py), register, list.
# Also copies the run's evidence into evidence/phase2/ for the README.
set -euo pipefail
JOB=$(cat "$P2/.job_full")
LAST=$(az ml model list -n cart-conversion --query "max_by([], &to_number(version)).version" -o tsv 2>/dev/null || true)
V=$(( ${LAST:-0} + 1 ))
python3 "$P2/project/model_yml.py" "$JOB" "$V"
az ml model create -f "$P2/project/model-v$V.yml" --query "{name:name, version:version}" -o table
az ml model list -n cart-conversion --query "[].{version:version, run:tags.training_run, auc:tags.test_roc_auc, base:tags.baseline_test_roc_auc}" -o table
echo "$V" > "$P2/.model_version"
D="$P2/runs/$JOB"; EV="$P2/../evidence/phase2"; mkdir -p "$EV/training" "$EV/deployment"
for f in metrics.json verdict.json splits.json environment.json per_day_test.csv slices_test.csv representative_errors.csv feature_importance.csv; do
  F=$(find "$D" -name "$f" -not -path "*/model/*" | head -1); [ -n "$F" ] && cp "$F" "$EV/training/"
done
for f in inputs.json expected.json; do cp "$(find "$D" -path "*consistency*" -name "$f" | head -1)" "$EV/deployment/"; done
cp "$(find "$D" -name sample-request.json | head -1)" "$EV/deployment/"
cp "$P2/project/model-v$V.yml" "$EV/training/"
LOG=$(find "$D" -name std_log.txt | head -1); [ -n "$LOG" ] && cp "$LOG" "$EV/training/std_log_full.txt"
echo "registered cart-conversion:$V; evidence copied to evidence/phase2/"
