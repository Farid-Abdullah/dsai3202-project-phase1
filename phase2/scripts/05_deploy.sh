#!/usr/bin/env bash
# Lab 10 steps 2.3-2.4: the endpoint (front door), then blue with all traffic. 10-20 min the first time.
# Usage: bash phase2/scripts/05_deploy.sh [model_version]   (default: the version 04 registered)
set -euo pipefail
V=${1:-$(cat "$P2/.model_version")}
sed "s#azureml:cart-conversion:[0-9]*#azureml:cart-conversion:$V#" "$P2/deploy/blue.yml" > "$P2/deploy/blue.resolved.yml"
grep "model:" "$P2/deploy/blue.resolved.yml"
if ! az ml online-endpoint show -n "$EP" -o none 2>/dev/null; then
  az ml online-endpoint create -f "$P2/deploy/endpoint.yml" --name "$EP" --query "{name:name, state:provisioning_state, auth:auth_mode}" -o table
fi
START=$(date +%s)
if az ml online-deployment show -n blue --endpoint-name "$EP" -o none 2>/dev/null; then
  az ml online-deployment update -f "$P2/deploy/blue.resolved.yml" --endpoint-name "$EP" -o none
else
  az ml online-deployment create -f "$P2/deploy/blue.resolved.yml" --endpoint-name "$EP" --all-traffic -o none
fi
echo "deployment took $(( ($(date +%s)-START)/60 )) min"
az ml online-deployment show -n blue --endpoint-name "$EP" --query "{name:name, state:provisioning_state, sku:instance_type, count:instance_count}" -o table
az ml online-endpoint show -n "$EP" --query "{uri:scoring_uri, traffic:traffic}" -o json
EV="$P2/../evidence/phase2/deployment"; mkdir -p "$EV"
az ml online-deployment show -n blue --endpoint-name "$EP" -o json > "$EV/deployment_blue.json"
az ml online-endpoint show -n "$EP" -o json | python3 -c "import json,sys; d=json.load(sys.stdin); d.pop('keys',None); print(json.dumps(d,indent=2))" > "$EV/endpoint.json"
az ml online-deployment get-logs -n blue --endpoint-name "$EP" --lines 200 | grep "INFO.*init:" | tail -1 | tee "$EV/init_log_line.txt" || true
