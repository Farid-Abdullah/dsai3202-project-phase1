#!/usr/bin/env bash
# Lab 8 step 3.2 (training env) + Lab 10 step 2.2 (serving env). The images are built later, on first use.
set -euo pipefail
az ml environment create -f "$P2/project/environment.yml" --query "{name:name, version:version}" -o table
az ml environment create -f "$P2/deploy/inference-env.yml" --query "{name:name, version:version}" -o table
