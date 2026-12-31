#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
for label in dev dev-repeat fresh-repeat; do
 seed=''
 if [[ $label == fresh-repeat ]]; then seed=$(cat fresh-r2.seed); fi
 ./run-r2.sh oracle "$label" "$seed"
 python3 validate_r2.py "$label"
done
for label in standalone_bypass nop decoupled_or_static r1_winner; do
 ./run-r2.sh "$label" "$label"
 python3 validate_r2.py "$label"
done
