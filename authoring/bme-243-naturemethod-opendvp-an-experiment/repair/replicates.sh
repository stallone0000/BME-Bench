#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
for i in "$@"; do
    offset=$(( $(cat repair/extra-offset) + i * 1000003 ))
    for rep in 1 2; do
        out="repair/final/hold${i}_${rep}"
        ./run.sh oracle "$offset" >"$out.json" 2>"$out.log"
        python3 repair/display.py "$out.json"
    done
done
