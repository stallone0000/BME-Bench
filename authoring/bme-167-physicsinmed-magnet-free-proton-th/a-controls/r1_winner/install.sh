#!/bin/bash
set -euo pipefail
cd /workspace
dir=$(dirname "$0")
for i in 9 12 14 26 32 43 52 55 58 63; do
    sed '/^PYTHONDONTWRITEBYTECODE=/d; /^find /d; /^grep /d' "$dir/command_$i.sh" | bash -e
done
sha256sum TimeCalculation/SVB.py Simulations/SimuPT.py WeightOptimisation/Optimisation.py >&2
