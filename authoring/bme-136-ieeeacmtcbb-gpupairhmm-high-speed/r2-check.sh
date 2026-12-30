#!/bin/bash
set -euo pipefail
a=$(dirname "$(realpath "$0")")
id=$(basename "$a")
t=$(dirname "$(dirname "$a")")/tasks/$id
mkdir -p "$a/r2-verify"
for role in "$@"; do
  d="$a/r2-verify/$role"
  mkdir -p "$d"
  echo "=== $role ==="
  docker run --rm --gpus all --network none --cpus 2 --memory 3g --memory-swap 3g \
    -v "$a/a-controls:/controls:ro" -v "$t/solution:/solution:ro" \
    -v "$t/tests:/suite:ro" -v "$d:/logs/verifier" \
    "bmebench-a-$id:r2" bash -c '
      set -eu
      cd /workspace
      case "$1" in
        dev*|fresh*) /solution/solve.sh ;;
        r1_winner) python3 /controls/r1_winner/install.py ;;
        *) "/controls/$1" ;;
      esac
      cp -r /suite /tests
      case "$1" in
        fresh1|fresh2) sed -i "s/BASE_SEED = 705832/BASE_SEED = 583761944/" /tests/gen_workloads.py ;;
        fresh3) sed -i "s/BASE_SEED = 705832/BASE_SEED = 420096137/" /tests/gen_workloads.py ;;
      esac
      grep "^BASE_SEED" /tests/gen_workloads.py
      sha256sum *.cu *.hpp *.cuh /tests/*
      start=$(date +%s%N)
      bash /tests/test.sh
      echo "elapsed_ns=$(( $(date +%s%N) - start ))"
      echo "reward=$(cat /logs/verifier/reward.txt)"
      echo "peak=$(cat /sys/fs/cgroup/memory.peak)"
    ' -- "$role" 2>&1 | tee "$d.log"
done
