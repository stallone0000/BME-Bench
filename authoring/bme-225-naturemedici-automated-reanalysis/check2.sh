#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")" && pwd)
id=${a##*/}
t=$(realpath "$a/../../tasks/$id")
tag=bmebench-a-$id:r2
for trial in "$@"; do
    seed=0; dseed=0; tests="$t/tests"
    case "$trial" in
        replay) install=/controls/r1_winner/install.sh; tests=$(realpath "$a/../../easy-pool/${id}__round-1/tests") ;;
        calibration) install=/solution/solve.sh; seed=324515 ;;
        pilot) install=/solution/solve.sh; seed=91352480 ;;
        pilot*|dev*) install=/solution/solve.sh ;;
        paired*) install=/solution/solve.sh; seed=$(cat "$a/r2/assays.seed") ;;
        replicate*) install=/solution/solve.sh; seed=$(sed -n "${trial#replicate}p" "$a/r2/replicates.seed") ;;
        fresh*) install=/solution/solve.sh; seed=$(cat "$a/r2/validation.seed") ;;
        *) install=/controls/$trial/install.sh ;;
    esac
    name="sql-bme225-r2-$trial-$$"
    trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
    trap 'exit 130' INT TERM HUP
    mount=(-v "$a/r2/assays.py:/assays.py:ro")
    if [[ "$trial" = replay ]]; then mount=(-v "$(dirname "$tests")/environment/pipeline.py:/workspace/pipeline.py:ro"); fi
    docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
        "${mount[@]}" --network none --memory=4g --memory-swap=4g --name "$name" \
        -v "$tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$a/a-controls:/controls:ro" \
        "$tag" bash -euc '
        bash "$1" >&2
        if [[ "$1" = /solution/solve.sh ]]; then python3 -B smoke.py >&2; fi
        if (( $2 )); then
            mkdir /tmp/stress
            cp /tests/*.py /tmp/stress
            if [[ "$4" = pilot ]]; then sed -i "s/n_families=1650/n_families=120/" /tmp/stress/grader.py; fi
            if [[ "$4" = paired* ]]; then
                python3 /assays.py "$2"
            else
                sed -i "s/^SEED = .*/SEED = ($2,)*4/" /tmp/stress/workloads.py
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
    ' bash "$install" "$seed" "$dseed" "$trial" >"$a/r2/$trial.json" 2>"$a/r2/$trial.log"
    trap - EXIT
    echo "$trial"
    cat "$a/r2/$trial.log"
done
