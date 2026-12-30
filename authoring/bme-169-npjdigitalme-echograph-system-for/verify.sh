#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=${PWD##*/}
task=$PWD/../../tasks/$id
target=$1
note=${2:-$target}
tests=$task/tests
case "$target" in
  replay) tests=$PWD/../../easy-pool/${id}__round-1/tests; install=$PWD/a-controls/r1_winner ;;
  alt*) tests=$PWD/calibration/$target; install=$task/solution ;;
  fresh) tests=$PWD/holdout; install=$task/solution ;;
  dev) install=$task/solution ;;
  *) install=$PWD/a-controls/$target ;;
esac
name=bme169-a-r2-$BASHPID
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 130' INT TERM HUP
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
    --name "$name" --network none --memory=4g --memory-swap=4g \
    -v "$tests:/tests:ro" -v "$install:/entry:ro" -v "$task/solution:/solution:ro" \
    bmebench-a-$id:r2 bash -ec '
      bash /entry/solve.sh >&2
      time bash /tests/test.sh >&2
      cat /sys/fs/cgroup/memory.peak >&2
      cat /logs/verifier/reward.txt >&2
      cat /logs/verifier/results.json' >results/"$note".json 2>results/"$note".log
python3 summary.py "$note"
