#!/bin/bash
set -eu
a=$(dirname "$(realpath "$0")")
id=$(basename "$a")
t="$(dirname "$(dirname "$a")")/tasks/$id"
mode=$1
suite=${2:-dev}
tests=$t/tests
if [[ $suite != dev ]]; then tests=$a/$suite; fi
out=$a/logs/r1-final/$suite-$mode
mkdir -p "$out"
name=sql-208-$suite-$mode-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 1' INT TERM
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g --name "$name" -v "$tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$a/a-controls:/controls:ro" -v "$out:/logs/verifier" bmebench-a-$id:r1 bash -ec '
bash /controls/r1.sh "$1"
if [[ $1 == oracle && -e /workspace/smoke.py && $2 != pilot && $2 != cal* ]]; then python3 /workspace/smoke.py; fi
start=$(date +%s)
bash /tests/test.sh
echo elapsed $(($(date +%s)-start))
echo memory_peak $(cat /sys/fs/cgroup/memory.peak)
cat /logs/verifier/reward.txt
' -- "$mode" "$suite" >"$out/log" 2>&1
cat "$out/log"
