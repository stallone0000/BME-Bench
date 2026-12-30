#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")" && pwd)
id=${a##*/}
t=$(realpath "$a/../../tasks/$id")
tag=bmebench-a-$id:r1
for trial in "$@"; do
    seed=0
    dseed=0
    case "$trial" in
        pilot*|dev*) install=/solution/solve.sh ;;
        calibration*) install=/solution/solve.sh; seed=632743 ;;
        fresh*) install=/solution/solve.sh; seed=$(cat "$a/r1/validation.seed"); dseed=$(cat "$a/r1/d.seed") ;;
        *) install=/controls/$trial/install.sh ;;
    esac
    name="sql-bme225-r1-$trial-$$"
    trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
    trap 'exit 130' INT TERM HUP
    docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
        --network none --memory=3g --memory-swap=3g --name "$name" \
        -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$a/a-controls:/controls:ro" \
        "$tag" bash -euc '
        bash "$1" >&2
        if (( $2 )); then
            mkdir /tmp/stress
            cp /tests/*.py /tmp/stress
            sed -i "s/^SEED = .*/SEED = $2/" /tmp/stress/workloads.py
            if (( $3 )); then
                sed -i "s/^    seed = SEED + 65537\*index/    seed = $3 if index == 3 else SEED + 65537*index/" /tmp/stress/workloads.py
                grep -q "seed = $3 if" /tmp/stress/workloads.py
            fi
            sed "s@/tests/@/tmp/stress/@" /tests/test.sh >/tmp/stress/test.sh
            runner=/tmp/stress/test.sh
        else
            runner=/tests/test.sh
        fi
        start=$(date +%s%N)
        bash "$runner" >&2
        end=$(date +%s%N)
        python3 -c "import json; d=json.load(open(\"/logs/verifier/results.json\")); assert d[\"reward\"]==float(open(\"/logs/verifier/reward.txt\").read()); d.update(wall_s=($end-$start)/1e9,peak_bytes=int(open(\"/sys/fs/cgroup/memory.peak\").read())); print(json.dumps(d,indent=2))"
    ' bash "$install" "$seed" "$dseed" >"$a/r1/$trial.json" 2>"$a/r1/$trial.log"
    trap - EXIT
    echo "$trial"
    cat "$a/r1/$trial.log"
done
