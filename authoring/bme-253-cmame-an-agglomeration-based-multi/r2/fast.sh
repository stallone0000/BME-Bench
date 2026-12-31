#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
a=$(dirname "$PWD")
id=$(basename "$a")
t=$(dirname "$(dirname "$a")")/tasks/$id
tag=bmebench-a-$id:r2
name=sql-bme253-r2-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 130' INT TERM HUP
for test in "$@"; do
    seed=6049327
    case $test in
      tune-*) seed=${test#tune-};;
      fresh*) seed=$(cat held.seed);;
      blind*) seed=$(cat blind.seed);;
      final*) seed=$(cat release.seed);;
    esac
    src="$t/solution/solve.sh"
    case $test in
      dev*|fresh*|blind*|final*|tune*|smoke*) ;;
      *) src="$a/a-controls/$test/solve.sh";;
    esac
    docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --cpuset-cpus=5-9,15-19 --network none --memory 3g --name "$name" -v "$src:/entry.sh:ro" -v "$a/a-controls/r1_winner:/winner:ro" -v "$t/tests:/tests:ro" "$tag" bash -ec '
    bash /entry.sh
    sha256sum estimate.py poly_utils.h
    if [[ $1 == smoke* ]]; then
        python3 smoke.py
        exit
    fi
    bash /tests/test.sh "$2"
    echo peak $(cat /sys/fs/cgroup/memory.peak)
    echo reward $(cat /logs/verifier/reward.txt)
    cat /logs/verifier/results.json' bash "$test" "$seed" > "$test.log" 2>&1 || { tail -50 "$test.log"; exit 1; }
    echo "$test"; head -13 "$test.log"
done
