#!/bin/bash
set -eu
a=$(cd "$(dirname "$0")" && pwd)
t=$(realpath "$a/../../tasks/$(basename "$a")")
for trial in "$@"; do
  case "$trial" in
    dev*|fresh*) prep="bash /solution/solve.sh && python3 smoke.py" ;;
    *) prep="bash /out/a-controls/$trial" ;;
  esac
  case "$trial" in
    fresh*) check="python3 -I -c 'import sys; sys.path.insert(0,\"/tests\"); import grade; sys.exit(0 if grade.evaluate(741328099) else 1)'" ;;
    *) check="bash /tests/test.sh && cat /logs/verifier/reward.txt" ;;
  esac
  docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --memory=3g --network none --name sql-bme351 -v "$a:/out:ro" -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" bmebench-a-bme-351-npjdigitalme-scaling-recurrence-aw:dev bash -c "set -e; $prep; $check; cat /sys/fs/cgroup/memory.peak" > "$a/$trial.log" 2>&1
  echo "$trial"; tail -5 "$a/$trial.log"
done
