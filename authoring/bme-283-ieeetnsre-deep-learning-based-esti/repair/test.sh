#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
a=$(realpath ..)
id=$(basename "$a")
t=$(realpath "$a/../../tasks/$id")
v=$t/tests
case $1 in
  legacy) v=$a/holdout;;
  original) v=$PWD/original;;
  dev) ;;
  *) v=$PWD/$1;;
esac
case "$2" in
 oracle) setup='/solution/solve.sh';;
 nop) setup='python3 smoke.py >&2';;
 standalone_bypass) setup='cp /controls/standalone_bypass.py /workspace/standalone.py';;
 strong_competent_baseline) setup='python3 /solution/install.py /controls/strong_competent_baseline.py';;
 decoupled_or_static) setup='python3 /solution/install.py /controls/decoupled_or_static.py';;
 *) exit 2;;
esac
name=sql-283-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
 --network none --memory=3g --memory-swap=3g --name "$name" \
 -v "$v:/tests:ro" -v "$t/solution:/solution:ro" -v "$a/a-controls:/controls:ro" "bmebench-a-$id:dev" \
 bash -ec "$setup; /tests/test.sh; cat /logs/verifier/reward.txt >&2; if test -f /logs/verifier/results.json; then cat /logs/verifier/results.json; fi; cat /sys/fs/cgroup/memory.peak >&2" >"results/$3.json" 2>"results/$3.log"
cat "results/$3.log"
python3 read.py results/"$3".json
