#!/usr/bin/env bash
# Lab 8 step 2.2: retain, register and read back.
# Usage: bash phase2/scripts/02_retain_data.sh project/features_v1_export/delta_v<V>   (printed by 07_training_snapshot)
set -euo pipefail
python3 "$P2/project/retain_data.py" "$SA" "${1:?give the export folder printed by the Databricks notebook}"
cat "$P2/project/data-asset.yml"
az ml data create -f "$P2/project/data-asset.yml" -o none
az ml data show -n cart-features -v 1 --query "{name:name,version:version,path:path,tags:tags}" -o json
mkdir -p "$P2/../evidence/phase2/data" && cp "$P2/.data_source.json" "$P2/../evidence/phase2/data/retained_manifest.json"
