#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/.."
for suite in dev stress; do
  seed=dev
  if [[ $suite == stress ]]; then seed=37052691; fi
  for rep in 1 2; do
    bash run-repair.sh oracle "$seed" "$suite$rep"
    tail -c 120 "repair/$suite$rep/results.json"
    echo
  done
done
python3 -B repair/check_runs.py
