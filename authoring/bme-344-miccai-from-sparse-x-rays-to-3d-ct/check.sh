#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=${PWD##*/}
task="$PWD/../../tasks/$id"
img=bmebench-a-$id:dev
mkdir -p results
for mode in "$@"; do
    script=/solution/solve.sh
    tests="$task/tests"
    case "$mode" in
        dev*) ;;
        blind*) tests="$PWD/unseen";;
        hold*) tests="$PWD/holdout";;
        smoke) script='/solution/solve.sh && python3 smoke.py && exit 0';;
        *) script="/controls/$mode.sh";;
    esac
    echo "run $mode"
    docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network=none --memory=3g --name "sql-344-$mode-$$" -v "$PWD/a-controls":/controls:ro -v "$tests":/tests:ro -v "$task/solution":/solution:ro "$img" bash -ec "bash $script && bash /tests/test.sh" >results/"$mode".log 2>&1
    tail -n 6 results/"$mode".log
done
