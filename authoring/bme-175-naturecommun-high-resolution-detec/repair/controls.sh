#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
for c in nop standalone_bypass decoupled_or_static; do ./check.sh "$c" dev 1; done
./check.sh strong_competent_baseline dev 1 &
base=$!
./check.sh strong_competent_baseline fresh 1
wait "$base"
