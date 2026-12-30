#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=${PWD##*/}
task=$PWD/../../tasks/$id
mkdir -p results
if [ "$1" = fresh ]; then
  testdir=$PWD/holdout
  mkdir -p "$testdir"
  cp "$task/tests/"* "$testdir/"
  sed -i "s/^SEED=.*/SEED=$(cat holdout.seed)/" "$testdir/grade.py"
else
  testdir=$task/tests
fi
case "$1" in
  fresh|dev) entry=/solution/solve.sh ;;
  *) entry=/controls/$1.sh ;;
esac
for ((i=1;i<=$2;i++)); do
  docker run --rm --network none --cpus 2 --memory=3g --memory-swap=3g \
    -v "$testdir:/tests:ro" -v "$task/solution:/solution:ro" -v "$PWD/a-controls:/controls:ro" \
    "bmebench-a-$id:dev" bash -ec "$entry; time bash /tests/test.sh; cat /sys/fs/cgroup/memory.peak; cat /logs/verifier/reward.txt" \
    > "results/$1-$i.log" 2>&1
done
