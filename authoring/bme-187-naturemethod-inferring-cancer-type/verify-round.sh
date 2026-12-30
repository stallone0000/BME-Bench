#!/bin/bash
# Reproduce the complete Round 1 evidence set serially.
set -euo pipefail
cd "$(dirname "$0")"
tag=bmebench-a-bme-187-naturemethod-inferring-cancer-type:r1
./run.sh build
trap 'docker rmi -f "$tag" || true' EXIT
./run.sh generate train 48103
./run.sh generate bank-798413 798413
./run.sh audit independent
./run.sh replay replay
for repeat in A B; do
    ./run.sh oracle "final-dev-$repeat"
    ./run.sh oracle "final-validation-$repeat" 798413
done
for variant in r0_winner strong_competent_baseline decoupled_or_static nop; do
    ./run.sh "$variant" "final-$variant"
done
for variant in two_stage standalone_bypass; do
    ./run.sh "$variant" "$variant"
done
python3 -B check.py
python3 -B handoff.py
python3 -B report.py
