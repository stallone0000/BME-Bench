#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")" && pwd)
t=$(cd "$a/../../tasks/$(basename "$a")" && pwd)
img=bmebench-a-$(basename "$a"):dev
for kind in "$@"; do
  dest="$a/results/release/$kind"
  mkdir -p "$dest"
  mounts=()
  case "$kind" in
    oracle*) patch="$t/solution/solve.sh";;
    *) patch="$a/a-controls/$kind/solve.sh"; mounts=(-v "$a/a-controls/$kind":/control:ro);;
  esac
  if [[ $kind == oracle-fresh* ]]; then
    sed 's/\[97021,f,s\]/[8317259,f,s]/' "$t/tests/phantom.py" > "$dest/phantom.py"
    mounts+=(-v "$dest/phantom.py":/tests/phantom.py:ro)
  fi
  docker run --rm --network=none --memory=3g --memory-swap=3g --cpus=2 \
    -v "$t/tests":/tests:ro -v "$patch":/patch.sh:ro "${mounts[@]}" \
    -v "$dest":/logs/verifier "$img" bash -ec '
    bash /patch.sh
    start=$(date +%s%N)
    bash /tests/test.sh
    echo elapsed_ns=$(($(date +%s%N)-start))
    echo peak_bytes=$(cat /sys/fs/cgroup/memory.peak)
    cat /logs/verifier/reward.txt' > "$dest/run.log" 2>&1
  echo "$kind"; tail -4 "$dest/run.log"
done
