#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
tag="bmebench-a-$(basename "$PWD"):r1"
t="$(realpath ../../tasks/$(basename "$PWD"))"
if [[ "$1" == build ]]; then docker build --network none -t "$tag" "$t/environment"; exit; fi
name="a173-r1-$$"
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 130' INT TERM HUP
step='bash /solution/solve.sh'
if [[ "$1" != oracle ]]; then step="bash /controls/$1/run.sh"; fi
case "${2:-dev}" in
  fresh) testcmd="bash /tests/test.sh fresh";;
  check) testcmd="python3 smoke.py && python3 -IB /private/crosscheck.py";;
  dev) testcmd="bash /tests/test.sh";;
  *) exit 2;;
esac
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
  --name "$name" --network none --memory=3g --memory-swap=3g \
  -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$PWD/a-controls:/controls:ro" -v "$PWD:/private:ro" \
  "$tag" bash -ec "$step; $testcmd; cat /sys/fs/cgroup/memory.peak"
