#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
for rep in 1 2; do
    ./run.sh oracle "$(cat repair/extra-offset)" >"repair/final/extra$rep.json" 2>"repair/final/extra$rep.log"
    python3 repair/display.py "repair/final/extra$rep.json"
done
