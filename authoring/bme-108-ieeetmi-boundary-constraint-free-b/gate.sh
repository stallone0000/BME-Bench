#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")" && pwd)
id=${a##*/}
t=${TASK:-"$a/../../tasks/$id"}
tag=bmebench-a-$id:dev
out="$a/repair/$1"
shift
mkdir -p "$out"
docker build --network none -t "$tag" "$a/../../tasks/$id/environment" > "$out/build-$1.log" 2>&1
for name in "$@"; do
  cmd="bash /controls/$name/install.sh"
  case "$name" in
    oracle*) cmd="bash /solution/solve.sh";;
    smoke) cmd="python3 smoke.py && exit 0";;
  esac
  mkdir -p "$out/$name"
  docker run --rm --memory=3g --memory-swap=3g --cpus=2 --network none \
    -v "$t/tests":/suite:ro -v "$t/solution":/solution:ro -v "$a/a-controls":/controls:ro \
    -v "$out/$name":/logs/verifier "$tag" bash -ec "cp -r /suite /tests
      $cmd
      time bash /tests/test.sh
      echo reward \$(cat /logs/verifier/reward.txt)
      echo peak_bytes \$(cat /sys/fs/cgroup/memory.peak)" > "$out/$name.log" 2>&1
  echo "$name"
  tail -5 "$out/$name.log"
done
