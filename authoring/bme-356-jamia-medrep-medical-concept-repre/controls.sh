#!/bin/bash
set -eu
cd "$(dirname "$0")"
for m in nop standalone_bypass decoupled_or_static strong_competent_baseline; do
    bash dev.sh "$m" bash /tests/test.sh > "logs/$m" 2>&1
    tail -7 "logs/$m"
done
