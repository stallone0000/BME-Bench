#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
a=$(dirname "$PWD")
id=$(basename "$a")
t=$(dirname "$(dirname "$a")")/tasks/$id
tag=bmebench-a-$id:r1
for label in "$@"; do
  mkdir -p "$label"
  cmd='/solution/solve.sh; python3 smoke.py'
  seed=176150
  case "$label" in
    calibrate*) seed=355170;;
    unseen*) seed=580710;;
    blind*) seed=441930;;
    holdout*) seed=628410;;
    fresh*) seed=860320;;
    nop|standalone_bypass|strong_competent_baseline|decoupled_or_static|r0_winner) cmd="/controls/$label.sh";;
  esac
  docker run --rm --network none --cpus 2 --memory 3g --memory-swap 3g \
    -v "$a/a-controls:/controls:ro" -v "$t/solution:/solution:ro" -v "$t/tests:/frozen:ro" \
    -v "$PWD/$label:/logs/verifier" "$tag" bash -ec "
      cp -r /frozen /tests
      sed -i 's/176150+/$seed+/' /tests/verify.py
      $cmd
      TIMEFORMAT='total_seconds %R'
      time /tests/test.sh
      cat /logs/verifier/reward.txt
      echo peak_bytes \$(cat /sys/fs/cgroup/memory.peak)
    " > "$label/run.log" 2>&1
  cat "$label/run.log"
  python3 summary.py "$label"
done
