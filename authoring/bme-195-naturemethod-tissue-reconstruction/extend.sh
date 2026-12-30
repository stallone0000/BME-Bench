#!/bin/bash
set -euo pipefail
a=$(dirname "$(realpath "$0")")
id=$(basename "$a")
t=$a/../../tasks/$id
case "$1" in
oracle) src="$t/solution";;
*) src="$a/a-controls/$1";;
esac
name="r1-section-$BASHPID"
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 1' INT TERM HUP
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g --memory-swap=3g --name "$name" \
  -v "$src":/ref:ro -v "$t/tests":/check:ro -v "$a/probes":/probes:ro "bmebench-a-$id:r1" bash -ec '
  cp -r /check /tests; chmod 700 /tests; mkdir /solution; chmod 700 /solution; cp -r /ref/. /solution/
  bash /solution/solve.sh
  case "$1" in
    smoke) python3 smoke.py;;
    pilot) python3 /probes/pilot.py 473291 "$2";;
    probe) python3 /probes/check.py;;
    *) cp /probes/extend.py /tests/verify_suite.py; if [ "$1" != 473291 ] || [ "$2" != 32 ]; then sed -i "s#^SEED = .*#SEED = $1#;s#^REPS = .*#REPS = $2#" /tests/verify_suite.py; fi
       time bash /tests/test.sh; cat /logs/verifier/results.json; cat /logs/verifier/reward.txt;;
  esac
  cat /sys/fs/cgroup/memory.peak
' bash "${2:-473291}" "${3:-32}"
