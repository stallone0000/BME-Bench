#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=bme-236-bioinformati-molpif-a-parameter-in
a=$PWD
t=$(realpath ../../tasks/$id)
img=bmebench-a-$id:dev
for method in "$@"; do
    name=sql-236-$$
    trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
    extra=()
    if [[ $method = fresh* ]]; then
        digest=$(sha256sum "$t/environment/CONTRACT.md")
        seeds="$((16#${digest:0:8})), $((16#${digest:8:8})), $((16#${digest:16:8}))"
        echo "Blind seeds $seeds"
        sed "s/^SEEDS = .*/SEEDS = ($seeds)/" "$t/tests/grade.py" > "$a/heldout.py"
        grep -Fx "SEEDS = ($seeds)" "$a/heldout.py"
        extra+=(-v "$a/heldout.py:/tests/grade.py:ro")
    fi
    if [[ $method = fresh* || $method = dev* ]]; then
        extra+=(-v "$t/solution:/solution:ro")
        setup='/solution/solve.sh; python3 smoke.py'
    else
        extra+=(-v "$a/a-controls:/private/a-controls:ro")
        setup=/private/a-controls/$method.sh
    fi
    echo "$method"
    docker run --name "$name" --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g --memory-swap=3g -v "$t/tests:/tests:ro" "${extra[@]}" "$img" bash -ec "$setup; time /tests/test.sh; cat /logs/verifier/reward.txt; cat /sys/fs/cgroup/memory.peak" 2>&1 | tee "logs/$method.log"
    trap - EXIT
done
