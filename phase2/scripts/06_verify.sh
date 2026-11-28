#!/usr/bin/env bash
# Phase-2 section III: functional checks, offline-vs-deployed consistency, client latency (Lab 10 section 3/4).
set -euo pipefail
cd "$P2/project"
python3 check_deployment.py
echo; python3 same_input_check.py
echo; python3 latency_check.py
