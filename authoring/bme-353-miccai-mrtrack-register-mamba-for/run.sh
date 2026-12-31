#!/bin/bash
set -eu
A=$(cd "$(dirname "$0")" && pwd)
id=$(basename "$A")
T=$(dirname "$(dirname "$A")")/tasks/$id
I=bmebench-a-$id:dev
D='docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network=none --memory=3g --memory-swap=3g'
mode=$1
testdir=$T/tests
case "$mode" in
  dev|fresh|regression|blind)
    action="sh /solution/solve.sh && python3 -B smoke.py"
    control=$A/a-controls/nop
    if [ "$mode" != dev ]; then testdir=$A/$mode; fi;;
  *) control=$A/a-controls/$mode
     action="sh /control/run.sh";;
esac
$D -v "$testdir:/tests:ro" -v "$T/solution:/solution:ro" -v "$control:/control:ro" "$I" bash -ec "
$action
SECONDS=0
bash /tests/test.sh
echo seconds=\$SECONDS
cat /sys/fs/cgroup/memory.peak
cat /logs/verifier/reward.txt"
