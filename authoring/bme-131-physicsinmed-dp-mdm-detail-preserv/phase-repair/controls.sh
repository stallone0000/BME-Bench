#!/bin/bash
set -eu
cd "$(dirname "$0")"
jobs=()
for c in nop standalone_bypass decoupled_or_static strong_competent_baseline independent_sense; do
    bash run.sh "$c" "verified-$c" &
    jobs+=($!)
done
for job in "${jobs[@]}"; do wait "$job"; done
