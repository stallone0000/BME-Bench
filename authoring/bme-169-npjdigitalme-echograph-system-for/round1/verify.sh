#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=${PWD##*/}
task=$PWD/../../tasks/$id
target=$1
note=${2:-$target}
tests=$task/tests
case "$target" in
  fresh) tests=$PWD/holdout; install=$task/solution ;;
  dev) install=$task/solution ;;
  *) install=$PWD/a-controls/$target ;;
esac
docker run --rm --network none --cpus 2 --memory=3g --memory-swap=3g \
    -v "$tests:/tests:ro" -v "$install:/entry:ro" -v "$task/solution:/solution:ro" \
    bmebench-a-$id:r1 bash -ec '
      bash /entry/solve.sh >&2
      time bash /tests/test.sh
      cat /sys/fs/cgroup/memory.peak >&2
      cat /logs/verifier/reward.txt >&2
      cat /logs/verifier/results.json' >results/"$note".json 2>results/"$note".log
python3 summary.py "$note"
