#!/bin/bash
set -euo pipefail
a=$(dirname "$(realpath "$0")")
id=$(basename "$a")
t=$(realpath "$a/../../tasks/$id")
tag=bmebench-a-$id:dev
mkdir -p "$a/evidence"
for job do
    tests=$t/tests
    action=/solution/solve.sh
    case $job in
        fresh*) tests=$a/fresh ;;
        blind*) tests=$a/blind ;;
        unseen*) tests=$a/unseen ;;
        dev*) ;;
        *) action=/controls/$job.sh ;;
    esac
    echo "Running $job"
    log="$a/evidence/$job.log"
    docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory 3g --memory-swap 3g \
        --name "sql-371-$job" -v "$tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$a/a-controls:/controls:ro" "$tag" bash -ec '
        bash "$1"
        time timeout 595 bash /tests/test.sh
        echo reward=$(cat /logs/verifier/reward.txt) peak=$(cat /sys/fs/cgroup/memory.peak)
        ' bash "$action" > "$log" 2>&1 || { tail -20 "$log"; exit 1; }
    tail -4 "$log"
done
