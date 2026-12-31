#!/bin/bash
# Use an independent results directory for manual repeats.
set -euo pipefail
cd "$(dirname "$0")"
candidate=${1:?supply oracle or a control folder name}
suite=${2:?supply dev, fresh or frozen}
label=${3:-"repeat-$candidate-$suite-$(date +%s%N)"}
if [[ -e r2/results/$label ]]; then echo "Existing evidence for $label" >&2; exit 1; fi
exec ./r2/run.sh "$candidate" "$suite" "$label"
