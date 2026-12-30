#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p repair
./build.sh > repair/build.log 2>&1
for name in strong_competent_baseline strong_refined nop standalone_bypass decoupled_or_static symmetric_demons oracle1 oracle2; do
    control=$name
    expected=0.0
    if [[ $name == oracle* ]]; then control=oracle; expected=1.0; fi
    ./run.sh "$control" "$name" > "repair/$name.log" 2>&1
    echo "$name $(cat repair/$name/reward.txt)"
    test "$(cat repair/$name/reward.txt)" = "$expected"
done
