#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
tag="bmebench-a-$(basename "$PWD"):r2"
t="$(realpath ../../tasks/$(basename "$PWD"))"
if [[ "$1" == build ]]; then docker build --network none -t "$tag" "$t/environment"; exit; fi
tests="$t/tests"
name="a173-r2-$$"
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 130' INT TERM HUP
step='bash /solution/solve.sh'
if [[ "$1" != oracle ]]; then step="bash /controls/$1/run.sh"; fi
case "${2:-dev}" in
  fresh) testcmd="bash /tests/test.sh --draw 890250031";;
  archive) tests="$(realpath ../../easy-pool/$(basename "$PWD")__round-1/tests)"; testcmd="bash /tests/test.sh";;
  check) testcmd="python3 smoke.py && python3 -IB /private/crosscheck.py";;
  pilot) testcmd="bash /tests/test.sh --draw 661713";;
  dev) testcmd="bash /tests/test.sh";;
  *) exit 2;;
esac
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
  --name "$name" --network none --memory=4g --memory-swap=4g \
  -v "$tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$PWD/a-controls:/controls:ro" -v "$PWD:/private:ro" \
  "$tag" bash -ec "$step; $testcmd; if test -e /logs/verifier/results.json; then cat /logs/verifier/results.json; fi; cat /sys/fs/cgroup/memory.peak"
