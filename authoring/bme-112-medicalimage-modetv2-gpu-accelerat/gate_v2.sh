#!/bin/bash
set -eu
cd "$(dirname "$0")"
mkdir -p repair/final
bash build.sh >repair/final/build.log 2>&1
for name in oracle1 oracle2 classical-lk calibrated_lk strong_competent_baseline strong_refined symmetric_demons decoupled_or_static nop standalone_bypass; do
  src=$name
  if [[ $name == oracle* ]]; then src=oracle; fi
  bash run.sh "$src" "final/$name" >"repair/final/$name.log" 2>&1
  echo "$name $(head -1 repair/final/$name.log)"
done
