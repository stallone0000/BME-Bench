#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
for rep in 1 2; do
    out="repair/final/new$rep"
    ./run.sh oracle "$(cat repair/new-offset)" >"$out.json" 2>"$out.log"
    python3 repair/display.py "$out.json"
done
