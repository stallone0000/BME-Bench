#!/bin/bash
set -eu
cd "$(dirname "$0")"
for tag in nop standalone_bypass decoupled_or_static strong_competent_baseline adaptive_covariance; do
    ./run.sh "$tag" 301 > "runs/$tag.log" 2>&1
done
