#!/bin/bash
set -euo pipefail
id=bme-185-iclr-controllable-sequence-editing
T=$PWD/tasks/$id
A=$PWD/authoring/$id
TAG=bmebench-a-$id:dev
check_system(){
  local mode=$1 suite=$2 suffix=$3 tests=$T/tests
  if [[ $suite == stress ]]; then
    tests=$(mktemp -d)
    cp "$T"/tests/* "$tests/"
    sed -i "s/^SEED=.*/SEED=$(cat "$A/stress.seed")/" "$tests/grade.py"
  fi
  echo "Running $mode $suite $suffix"
  docker run --rm --network none --cpus=2 --memory=3g --memory-swap=3g -v "$tests:/tests:ro" -v "$T/solution:/solution:ro" -v "$A/a-controls:/controls:ro" "$TAG" bash -euc '
      if [ "$1" = oracle ]; then
          bash /solution/solve.sh
      else
          bash "/controls/$1.sh"
      fi
      bash /tests/test.sh
      echo reward=$(cat /logs/verifier/reward.txt)
      echo peak=$(cat /sys/fs/cgroup/memory.peak)
  ' check "$mode" 2>&1 | tee "$A/$mode-$suite-$suffix.log"
  if [[ $suite == stress ]]; then rm -r "$tests"; fi
}
check_system "$@"
