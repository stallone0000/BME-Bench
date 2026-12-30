#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")" && pwd)
id=${a##*/}
t=$(realpath "$a/../../tasks/$id")
tag=bmebench-a-$id:dev
mkdir -p "$a/repair"
for trial in "$@"; do
    seed=0
    case "$trial" in
        caldev|dev[12]) install=/solution/solve.sh ;;
        calstress) install=/solution/solve.sh; seed=20261230 ;;
        fresh[12]) install=/solution/solve.sh; seed=20261231 ;;
        nop|standalone_bypass|decoupled_or_static|strong_competent_baseline) install=/controls/$trial ;;
        *) exit 2 ;;
    esac
    name="sql-bme225-repair-$trial-$$"
    trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
    docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
        --network none --memory=3g --memory-swap=3g --name "$name" \
        -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$a/a-controls:/controls:ro" \
        "$tag" bash -euc '
        "$1" >&2
        if (( $2 )); then
            mkdir /tmp/stress
            cp /tests/*.py /tmp/stress
            echo "for i, spec in enumerate(COHORT_SPECS): spec[\"seed\"] = $2 + i*104729" >> /tmp/stress/workloads.py
            sed "s@/tests/@/tmp/stress/@" /tests/test.sh >/tmp/stress/test.sh
            runner=/tmp/stress/test.sh
        else
            runner=/tests/test.sh
        fi
        start=$(date +%s%N)
        bash "$runner" >&2
        end=$(date +%s%N)
        python3 -c "import json; d=json.load(open(\"/logs/verifier/results.json\")); assert d[\"reward\"]==float(open(\"/logs/verifier/reward.txt\").read()); d.update(wall_s=($end-$start)/1e9,peak_bytes=int(open(\"/sys/fs/cgroup/memory.peak\").read())); print(json.dumps(d,indent=2))"
    ' bash "$install" "$seed" >"$a/repair/$trial.json" 2>"$a/repair/$trial.log"
    trap - EXIT
    echo "$trial"
    cat "$a/repair/$trial.log"
done
