#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
for i in nop standalone_bypass decoupled_or_static strong_competent_baseline; do
    ./run.sh "$i" 2>&1 | tee "$i.log"
    grep -qx '0.0' "$i.log"
done
