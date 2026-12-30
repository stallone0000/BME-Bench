#!/usr/bin/env bash
# Reproduce the frozen matrix sequentially with separate disposable containers.
set -euo pipefail
cd "$(dirname "$0")"
./run.sh build
trap './run.sh clean' EXIT
./run.sh r0_winner archive
./run.sh oracle smoke
./run.sh oracle dev
./run.sh oracle repeat
./run.sh oracle validation 271828
for control in r0_winner strong_competent_baseline decoupled_or_static standalone_bypass nop; do
    ./run.sh "$control" "$control"
done
python3 -B verify_evidence.py
