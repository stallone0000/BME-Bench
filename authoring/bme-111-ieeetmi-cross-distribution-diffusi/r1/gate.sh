#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
./rebuild.sh
for tail in "" "_repeat"; do
    ./run.sh oracle "oracle_dev$tail"
    ./run.sh oracle "oracle_fresh$tail" "$(cat fresh-seed)"
done
for ctrl in r0_winner strong_competent_baseline decoupled_or_static standalone_bypass nop lsqr_adapter; do
    ./run.sh "$ctrl" "$ctrl"
done
python3 check.py | tee checks.log
