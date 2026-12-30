#!/bin/bash
set -eu
cd "$(dirname "$0")"
a=$(dirname "$PWD")
id=$(basename "$a")
t=$(realpath "$a/../../tasks/$id")
src=$a/a-controls/$1
if [ "$1" = solution ]; then src=$t/solution; fi
dest=$PWD/$2
mkdir -p "$dest"
extra=()
if [ "${3:-}" ]; then
  sed "s/624179+/$3+/" "$t/tests/runs.py" > "$dest/runs.py"
  extra=(-v "$dest/runs.py:/tests/runs.py:ro")
fi
docker run --rm --network none --cpus 2 --cpuset-cpus 5-9,15-19 --memory 3g --memory-swap 3g -v "$t/tests:/tests:ro" "${extra[@]}" -v "$src:/solution:ro" -v "$dest:/logs/verifier" bmebench-a-$id:dev bash -ec '
bash /solution/solve.sh
start=$(date +%s%N)
/tests/test.sh
echo elapsed_ms $((($(date +%s%N)-start)/1000000))
echo memory_peak $(cat /sys/fs/cgroup/memory.peak)
echo reward $(cat /logs/verifier/reward.txt)' >"$dest/log" 2>&1
tail -4 "$dest/log"
