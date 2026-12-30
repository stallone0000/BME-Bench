#!/bin/bash
set -euo pipefail
a=$(dirname "$(realpath "$0")")
id=$(basename "$a")
t=$(dirname "$(dirname "$a")")/tasks/$id
mkdir -p "$a/r1-verify"

run_one() {
  local role="$1"
  echo "=== Running $role ==="
  local setup=/solution/solve.sh
  case "$role" in
    dev*|fresh*) ;;
    *) setup="/controls/r1_$role" ;;
  esac
  mkdir -p "$a/r1-verify/$role"
  docker run --rm --gpus all --network none --cpus 2 --memory 3g --memory-swap 3g \
    -v "$a/a-controls:/controls:ro" \
    -v "$t/solution:/solution:ro" \
    -v "$t/tests:/suite:ro" \
    -v "$a/r1-verify/$role:/logs/verifier" \
    "bmebench-a-$id:r1" bash -c '
      set -eu
      cd /workspace
      "$1"
      cp -r /suite /tests
      case "$2" in
        fresh1|fresh2) sed -i "s/BASE_SEED = 419283/BASE_SEED = 91827361/" /tests/suite.py ;;
        fresh3)        sed -i "s/BASE_SEED = 419283/BASE_SEED = 55192047/" /tests/suite.py ;;
      esac
      start=$(date +%s%N)
      rc=0
      bash /tests/test.sh || rc=$?
      echo "elapsed_ns=$(( $(date +%s%N) - start ))"
      echo "rc=$rc reward=$(cat /logs/verifier/reward.txt)"
      echo "peak=$(cat /sys/fs/cgroup/memory.peak)"
    ' -- "$setup" "$role" 2>&1 | tee "$a/r1-verify/$role.log"
}

for role in "$@"; do
  run_one "$role"
done
