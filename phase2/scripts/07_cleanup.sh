#!/usr/bin/env bash
# Lab 10 step 4.5: delete ONLY the endpoint (it bills every hour it exists). Keeps both environments, the data
# asset, the retained snapshot, every model version and the job history, so 05_deploy.sh brings it back.
set -euo pipefail
az ml online-endpoint delete -n "$EP" --yes || true
az ml online-endpoint list --query "[?name=='$EP']" -o table
echo "an empty list means $EP is gone; nothing else was deleted"
