#!/bin/bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
a=$(dirname "$here")
id=$(basename "$a")
t=$(dirname "$(dirname "$a")")/tasks/$id
tag=bmebench-a-$id:r1
name=sql-bme253-r1-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 130' INT TERM HUP
for test in "$@"; do
    seed=4186932
    if [[ $test == tune-* ]]; then seed=${test#tune-}; fi
    case $test in
      fresh*) seed=$(cat "$here/validation.seed");;
    esac
    src="$t/solution/solve.sh"
    case $test in
      dev*|fresh*|tune*|smoke*) ;;
      *) src="$a/a-controls/$test/solve.sh";;
    esac
    docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory 3g --name "$name" -v "$src:/entry.sh:ro" -v "$a/a-controls/r0_winner:/winner:ro" -v "$t/tests:/tests:ro" -v "$a/audit.py:/audit.py:ro" "$tag" bash -ec '
    bash /entry.sh
    sha256sum estimate.py poly_utils.h
    if [[ $1 == smoke* ]]; then
        python3 smoke.py
        PYTHONPATH=/opt/fixed python3 /audit.py
        exit
    fi
    bash /tests/test.sh "$2"
    echo peak $(cat /sys/fs/cgroup/memory.peak)
    echo reward $(cat /logs/verifier/reward.txt)' bash "$test" "$seed" > "$here/$test.log" 2>&1 || { cat "$here/$test.log"; exit 1; }
    echo "$test"; tail -3 "$here/$test.log"
done
