#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
a=$PWD
id=$(basename "$a")
t=$(realpath "../../tasks/$id")
mkdir -p checks
sed 's/else 827139/else 35107943/' "$t/tests/grade.py" > checks/fresh.py
for c in "$@"; do
    bind=()
    if [[ $c == fresh* ]]; then bind=(-v "$a/checks/fresh.py:/tests/grade.py:ro"); fi
    action="/controls/$c.sh"
    if [[ $c == oracle* || $c == fresh* ]]; then action='/solution/solve.sh && python3 smoke.py'; fi
    echo "$c"
    docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --memory=3g --network=none --name sql-bme262-check -v "$t/tests:/tests:ro" "${bind[@]}" -v "$t/solution:/solution:ro" -v "$a/a-controls:/controls:ro" "bmebench-a-$id:dev" bash -ec "$action && bash /tests/test.sh && cat /logs/verifier/reward.txt && cat /sys/fs/cgroup/memory.peak" > "checks/$c.log" 2>&1 || { cat "checks/$c.log"; exit 1; }
    tail -c 400 "checks/$c.log"
done
