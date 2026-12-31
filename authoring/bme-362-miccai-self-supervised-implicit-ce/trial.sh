#!/bin/bash
set -eu
cd "$(dirname "$0")"
A=$PWD
id=$(basename "$A")
T=$(realpath "../../tasks/$id")
tag=bmebench-a-$id:dev
name=$1
job=$2
testpath=$T/tests
action=/solution/solve.sh
case "$job" in
  fresh|blind) testpath=$A/$job-tests ;;
  dev) ;;
  *) action=/controls/$job.sh ;;
esac
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network=none --memory=3g --memory-swap=3g -v "$T/solution:/solution:ro" -v "$testpath:/tests:ro" -v "$A/a-controls:/controls:ro" "$tag" bash -ec "$action; time /tests/test.sh; echo reward \$(cat /logs/verifier/reward.txt); echo peak \$(cat /sys/fs/cgroup/memory.peak)" > "$A/$name.log" 2>&1
tail -10 "$A/$name.log"
