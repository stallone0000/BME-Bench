#!/bin/bash
set -eu
a=$(cd "$(dirname "$0")" && pwd)
id=$(basename "$a")
t=$(dirname "$(dirname "$a")")/tasks/$id
tag=bmebench-a-$id:dev
for test in "$@"; do
    src="$t/solution/solve.sh"
    case $test in
      dev*|fresh*) ;;
      *) src="$a/a-controls/$test.sh";;
    esac
    tests="$t/tests"
    if [[ $test == fresh* ]]; then tests="$a/stress"; fi
    docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory 3g -v "$src:/entry.sh:ro" -v "$tests:/tests:ro" "$tag" bash -ec '
    bash /entry.sh
    bash /tests/test.sh
    echo peak $(cat /sys/fs/cgroup/memory.peak)
    echo reward $(cat /logs/verifier/reward.txt)' > "$a/$test.log" 2>&1
    echo "$test"; tail -3 "$a/$test.log"
done
