#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
for tag in nop standalone_bypass strong_competent_baseline decoupled_or_static calibration_only single_event round0; do
    ./verify.sh "$tag" "$tag"
done
