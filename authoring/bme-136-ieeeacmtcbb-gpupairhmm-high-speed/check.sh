#!/bin/bash
set -euo pipefail
a=$(dirname "$(realpath "$0")")
id=$(basename "$a")
t=$(dirname "$(dirname "$a")")/tasks/$id
mkdir -p "$a/round2"
for role in "$@"; do
  echo "Checking $role"
  suite=$t/tests
  setup=/solution/solve.sh
  case "$role" in
    dev*|fresh*) ;;
    *) setup=/controls/$role ;;
  esac
  mkdir -p "$a/round2/$role"
  docker run --rm --gpus all --network none --cpus 2 --memory 3g --memory-swap 3g \
    -v "$a/a-controls:/controls:ro" -v "$t/solution:/solution:ro" -v "$suite:/suite:ro" \
    -v "$a/round2/$role:/logs/verifier" "bmebench-a-$id:dev" bash -c '
    set -eu
    cd /workspace
    "$1"
    cp -r /suite /tests
    case "$2" in
      fresh*) sed -i "s/285613/64178291/" /tests/panels.py ;;
    esac
    start=$(date +%s%N)
    rc=0
    bash /tests/test.sh || rc=$?
    echo "elapsed_ns=$(( $(date +%s%N) - start ))"
    echo "rc=$rc reward=$(cat /logs/verifier/reward.txt)"
    echo "peak=$(cat /sys/fs/cgroup/memory.peak)"
  ' -- "$setup" "$role" 2>&1 | tee "$a/round2/$role.log"
done
