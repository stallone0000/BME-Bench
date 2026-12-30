#!/bin/bash
set -eu
cd "$(dirname "$0")"
mkdir -p repair/bias
bash build.sh >repair/bias/build.log 2>&1
for name in oracle1 oracle2 nop standalone_bypass decoupled_or_static strong_competent_baseline calibrated_lk; do
  src=$name
  if [[ $name == oracle* ]]; then src=oracle; fi
  bash run.sh "$src" "bias/$name" >"repair/bias/$name.log" 2>&1
  echo "$name $(cat repair/bias/$name/reward.txt)"
done
