#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
for ctrl in smoke nop standalone_bypass decoupled_or_static strong_competent_baseline; do
    ./run.sh "$ctrl" "$ctrl"
done
for iteration in 1 2; do
    ./run.sh "dev$iteration" oracle
done
