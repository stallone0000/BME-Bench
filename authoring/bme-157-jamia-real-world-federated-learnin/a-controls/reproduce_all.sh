#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
trap './run.sh clean' EXIT
./run.sh build
./run.sh oracle smoke
./run.sh oracle dev
./run.sh oracle repeat
./run.sh oracle unseen 314159
./run.sh oracle unseen-repeat 314159
for control in nop standalone_bypass decoupled_or_static strong_competent_baseline r0_winner; do
    ./run.sh "$control" "$control"
done
python3 -B verify_evidence.py
