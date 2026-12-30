#!/bin/bash
set -euo pipefail
a=$(dirname "$(realpath "$0")")
id=$(basename "$a")
t=$(realpath "$a/../../tasks/$id")
case "$1" in
oracle) src="$t/solution";;
*) src="$a/a-controls/$1";;
esac
name="sql-r2-195-$BASHPID"
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 1' INT TERM HUP
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --cpuset-cpus=5-9,15-19 --network none --memory=4g --memory-swap=4g --name "$name" \
  -v "$src":/ref:ro -v "$t/tests":/check:ro -v "$a/probes":/probes:ro "bmebench-a-$id:r2" bash -ec '
  cp -r /check /tests; mkdir /solution; cp -r /ref/. /solution/
  bash /solution/solve.sh
  case "$1" in
    smoke) python3 smoke.py;;
    gradient) PYTHONPATH=/workspace:/tests python3 /probes/gradient.py;;
    physics) PYTHONPATH=/workspace:/tests python3 /probes/physics.py;;
    *) if [ "$1" != 0 ]; then sed -i "s/^OFFSET = .*/OFFSET = $1/" /tests/verify_suite.py; fi
       if [ "$2" != full ]; then sed -i "s/^SECTIONS_PER_REGIME = .*/SECTIONS_PER_REGIME = $2/" /tests/limits.py; fi
       time bash /tests/test.sh; cat /logs/verifier/results.json; cat /logs/verifier/reward.txt;;
  esac
  cat /sys/fs/cgroup/memory.peak
' bash "${2:-0}" "${3:-full}"
