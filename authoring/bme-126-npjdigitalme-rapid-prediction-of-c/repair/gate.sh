#!/bin/bash
set -euo pipefail
a=$(dirname "$(dirname "$(realpath "$0")")")
id=$(basename "$a")
t=$(dirname "$(dirname "$a")")/tasks/$id
img=bmebench-a-$id:dev
cd "$a/repair"
for label in "$@"; do
  mkdir -p "$label"
  cmd='/solution/solve.sh; python3 smoke.py'
  seed=704610
  case "$label" in
    stress*) seed=925371;;
    diagnostic*) seed=813062;;
    fresh*) seed=347920;;
    nop|standalone_bypass|strong_competent_baseline|soft_assignment|decoupled_or_static) cmd="/controls/$label.sh";;
  esac
  docker run --rm --network none --cpus 2 --memory 3g --memory-swap 3g     -v "$a/a-controls:/controls:ro"     -v "$t/solution:/solution:ro" -v "$t/tests:/frozen:ro" -v "$PWD/$label:/logs/verifier"     "$img" bash -ec "
      cp -r /frozen /tests
      sed -i 's/704610+/$seed+/' /tests/verify.py
      $cmd
      TIMEFORMAT='total_seconds %R'
      time /tests/test.sh
      cat /logs/verifier/reward.txt
      echo peak_bytes \$(cat /sys/fs/cgroup/memory.peak)
    " > "$label/run.log" 2>&1
  cat "$label/run.log"
  python3 summary.py "$label"
done
