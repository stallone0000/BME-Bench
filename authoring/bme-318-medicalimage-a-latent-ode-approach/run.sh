#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=bme-318-medicalimage-a-latent-ode-approach
t="$(realpath "../../tasks/$id")"
for label in "$@"; do
    suite=35719
    case "$label" in
        fresh*) suite=90134077 ;;
        blind*) suite=55381064 ;;
    esac
    case "$label" in
        dev*|fresh*|blind*) src="$t/solution"; install='bash /control/solve.sh' ;;
        *) src="$PWD/a-controls/$label"; install='bash /control/install.sh' ;;
    esac
    echo "$label"
    docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g --name "sql-motion318-$$" -v "$src:/control:ro" -v "$t/tests:/payload:ro" \
        bmebench-a-$id:dev bash -ec "cp -r /payload /tests
        sed -i 's/^SEED = .*/SEED = $suite/' /tests/grade.py
        $install
        bash /tests/test.sh
        echo reward \$(cat /logs/verifier/reward.txt)
        echo peak \$(cat /sys/fs/cgroup/memory.peak)" 2>&1 | tee "$label.log"
done
